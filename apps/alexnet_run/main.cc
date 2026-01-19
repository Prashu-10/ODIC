#include "apps/alexnet_run/args.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "core/logging.h"
#include "io/image_preprocess.h"
#include "io/model_loader.h"
#include "io/tensor_io.h"
#include "io/weights_loader.h"
#include "runtime/arena.h"
#include "runtime/executor.h"
#include "runtime/memory_planner.h"

namespace aln::app {

static RunArgs Defaults() { return RunArgs{}; }

RunArgs ParseRunArgs(int argc, char** argv) {
  RunArgs a = Defaults();
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto nexts = [&](std::string* dst) { if (i + 1 < argc) *dst = argv[++i]; };
    if (k == "--model") nexts(&a.model_json);
    else if (k == "--weights") nexts(&a.weights_bin);
    else if (k == "--scales") nexts(&a.scales_bin);
    else if (k == "--input") nexts(&a.input_rgb_u8);
    else if (k == "--labels") nexts(&a.labels_txt);
    else if (k == "--ram") a.use_mmap = false;
    else if (k == "--mmap") a.use_mmap = true;
    else if (k == "--nchw") a.nchw = true;
    else if (k == "--nhwc") a.nchw = false;
    else if (k == "--topk" && i + 1 < argc) a.topk = std::atoi(argv[++i]);
    else if (k == "--in_scale" && i + 1 < argc) a.input_scale = std::atof(argv[++i]);
    else if (k == "--in_zero" && i + 1 < argc) a.input_zero = std::atoi(argv[++i]);
  }
  return a;
}

static std::vector<std::string> LoadLabels(const std::string& path) {
  std::vector<std::string> labels;
  std::ifstream fin(path);
  if (!fin.good()) return labels;
  std::string line;
  while (std::getline(fin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    labels.push_back(line);
  }
  return labels;
}

static bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
static std::string StripSuffix(const std::string& s, const std::string& suf) {
  return EndsWith(s, suf) ? s.substr(0, s.size() - suf.size()) : s;
}

static Status BindWeightsByName(const Graph& g, const WeightStore& ws, RunContext* ctx) {
  if (!ctx) return Status(StatusCode::kInvalidArgument, "ctx null");
  for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
    const Tensor& t = g.tensor((int)tid);
    if (!t.is_weight) continue;

    if (EndsWith(t.name, "_w")) {
      const std::string key = StripSuffix(t.name, "_w");
      const WeightBlob* wb = ws.Get(key);
      if (!wb || !wb->w_i8) return Status(StatusCode::kNotFound, "missing weights for key: " + key);
      ctx->tensor_ptrs[tid] = (void*)wb->w_i8;

    } else if (EndsWith(t.name, "_b")) {
      const std::string key = StripSuffix(t.name, "_b");
      const WeightBlob* wb = ws.Get(key);
      if (!wb || !wb->b_i32) return Status(StatusCode::kNotFound, "missing bias for key: " + key);
      ctx->tensor_ptrs[tid] = (void*)wb->b_i32;

    } else {
      return Status(StatusCode::kInvalidArgument, "weight tensor name must end with _w or _b: " + t.name);
    }
  }
  return Status::Ok();
}

static int FindTensorByName(const Graph& g, const std::string& name) {
  for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
    if (g.tensor((int)tid).name == name) return (int)tid;
  }
  return -1;
}

static void PickIO(const Graph& g, int* in_tid, int* out_tid) {
  int input = FindTensorByName(g, "input");
  if (input < 0) {
    for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
      if (!g.tensor((int)tid).is_weight) { input = (int)tid; break; }
    }
  }

  // Prefer common names; else last non-weight tensor.
  int out = FindTensorByName(g, "pool5_out");
  if (out < 0) out = FindTensorByName(g, "prob");
  if (out < 0) out = FindTensorByName(g, "logits");
  if (out < 0) {
    for (int tid = (int)g.num_tensors() - 1; tid >= 0; --tid) {
      if (!g.tensor(tid).is_weight) { out = tid; break; }
    }
  }

  *in_tid = input;
  *out_tid = out;
}

static std::vector<std::pair<int, float>> TopK(const float* probs, int n, int k) {
  std::vector<std::pair<int, float>> v;
  v.reserve((size_t)n);
  for (int i = 0; i < n; ++i) v.push_back({i, probs[i]});
  if (k > n) k = n;
  std::partial_sort(v.begin(), v.begin() + k, v.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });
  v.resize((size_t)k);
  return v;
}

static void PrintShape(const std::vector<int>& s) {
  std::cout << "[";
  for (size_t i = 0; i < s.size(); ++i) {
    std::cout << s[i];
    if (i + 1 < s.size()) std::cout << ",";
  }
  std::cout << "]";
}

}  // namespace aln::app

int main(int argc, char** argv) {
  using namespace aln;
  using namespace aln::app;

  GlobalLogConfig().level = LogLevel::kInfo;

  RunArgs args = ParseRunArgs(argc, argv);

  Graph g;
  Status s = LoadModelJson(args.model_json, &g, {});
  if (!s.ok()) { std::cerr << "LoadModelJson: " << s.ToString() << "\n"; return 2; }

  WeightStore ws;
  s = args.use_mmap ? ws.MMapFromFiles(args.weights_bin, args.scales_bin)
                    : ws.LoadFromFiles(args.weights_bin, args.scales_bin);
  if (!s.ok()) { std::cerr << "WeightStore: " << s.ToString() << "\n"; return 3; }

  MemoryPlanner planner;
  PlanResult plan;
  s = planner.Plan(g, &plan);
  if (!s.ok()) { std::cerr << "Plan: " << s.ToString() << "\n"; return 4; }

  Arena arena;
  arena.Reserve(plan.peak_arena_bytes);

  Executor ex;
  RunContext ctx;
  s = ex.Bind(g, arena, &ctx);
  if (!s.ok()) { std::cerr << "Bind: " << s.ToString() << "\n"; return 5; }

  s = BindWeightsByName(g, ws, &ctx);
  if (!s.ok()) { std::cerr << "BindWeights: " << s.ToString() << "\n"; return 6; }

  int in_tid = -1, out_tid = -1;
  PickIO(g, &in_tid, &out_tid);
  if (in_tid < 0 || out_tid < 0) { std::cerr << "PickIO failed\n"; return 7; }

  // Load raw input RGB blob
  std::vector<uint8_t> rgb;
  s = ReadFileToBytes(args.input_rgb_u8, &rgb);
  if (!s.ok()) { std::cerr << "Read input: " << s.ToString() << "\n"; return 8; }
  if (rgb.empty()) { std::cerr << "Input file empty: " << args.input_rgb_u8 << "\n"; return 8; }

  // Preprocess into int8 input
  const Tensor& in_t = g.tensor(in_tid);
  if (in_t.dtype != DType::kI8) { std::cerr << "Input tensor must be i8\n"; return 9; }

  PreprocessOptions popt;
  popt.H = (in_t.shape.size() >= 4) ? in_t.shape[2] : 224;
  popt.W = (in_t.shape.size() >= 4) ? in_t.shape[3] : 224;
  popt.nchw = args.nchw;
  popt.out_q.scale = args.input_scale;
  popt.out_q.zero = args.input_zero;

  std::vector<int8_t> in_i8;
  s = PreprocessRGBU8ToI8(rgb.data(), rgb.size(), &in_i8, popt);
  if (!s.ok()) { std::cerr << "Preprocess: " << s.ToString() << "\n"; return 10; }

  void* in_ptr = ctx.tensor_ptrs[(size_t)in_tid];
  if (!in_ptr) { std::cerr << "Input ptr null\n"; return 11; }
  std::memcpy(in_ptr, in_i8.data(), in_i8.size());

  // Run
  s = ex.Run(g, ctx);
  if (!s.ok()) { std::cerr << "Run: " << s.ToString() << "\n"; return 12; }

  // Output
  const Tensor& out_t = g.tensor(out_tid);
  void* out_ptr = ctx.tensor_ptrs[(size_t)out_tid];
  if (!out_ptr) { std::cerr << "Output ptr null\n"; return 14; }

  std::cout << "Output: " << out_t.name << " dtype=" << (int)out_t.dtype
            << " bytes=" << out_t.bytes << " shape=";
  PrintShape(out_t.shape);
  if (out_t.dtype == DType::kI8) {
    std::cout << " q(scale=" << out_t.q.scale << ", zero=" << out_t.q.zero << ")";
  }
  std::cout << "\n";

  if (out_t.dtype == DType::kF32) {
    const float* probs = static_cast<const float*>(out_ptr);
    int classes = (!out_t.shape.empty()) ? out_t.shape.back() : 0;
    if (classes <= 0) { std::cerr << "Invalid output shape\n"; return 15; }

    auto top = TopK(probs, classes, args.topk);
    auto labels = LoadLabels(args.labels_txt);

    std::cout << "Top-" << args.topk << ":\n";
    for (auto& kv : top) {
      const int idx = kv.first;
      const float p = kv.second;
      std::cout << idx << "\t" << p;
      if (idx >= 0 && idx < (int)labels.size() && !labels[(size_t)idx].empty()) {
        std::cout << "\t" << labels[(size_t)idx];
      }
      std::cout << "\n";
    }
    return 0;
  }

  if (out_t.dtype == DType::kI8) {
    const int8_t* p = static_cast<const int8_t*>(out_ptr);

    // numel
    size_t numel = 1;
    for (int d : out_t.shape) numel *= (size_t)d;

    int mn = 127, mx = -128;
    for (size_t i = 0; i < numel; ++i) {
      int v = (int)p[i];
      mn = std::min(mn, v);
      mx = std::max(mx, v);
    }

    std::cout << "INT8 stats: min=" << mn << " max=" << mx << "\n";
    std::cout << "First 64 values:";
    const size_t nprint = std::min<size_t>(64, numel);
    for (size_t i = 0; i < nprint; ++i) std::cout << " " << (int)p[i];
    std::cout << "\n";
    return 0;
  }

  std::cout << "Output dtype not handled in app.\n";
  return 0;
}

