#include "apps/alexnet_bench/bench_utils.h"

#include <algorithm>
#include <cstring>
#include <iostream>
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

static bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
static std::string StripSuffix(const std::string& s, const std::string& suf) {
  if (!EndsWith(s, suf)) return s;
  return s.substr(0, s.size() - suf.size());
}

static Status BindWeightsByName(const Graph& g, const WeightStore& ws, RunContext* ctx) {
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
  int prob = FindTensorByName(g, "prob");
  if (prob < 0) {
    for (int tid = (int)g.num_tensors() - 1; tid >= 0; --tid) {
      if (!g.tensor(tid).is_weight) { prob = tid; break; }
    }
  }
  *in_tid = input;
  *out_tid = prob;
}

}  // namespace aln::app

int main(int argc, char** argv) {
  using namespace aln;
  using namespace aln::app;

  std::string model = "assets/models/alexnet/alexnet.json";
  std::string weights = "assets/models/alexnet/weights.bin";
  std::string scales  = "assets/models/alexnet/scales.bin";
  std::string input   = "assets/testdata/cat_224x224_rgb.bin";
  int iters = 50;
  bool use_mmap = true;

  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&](std::string* dst) { if (i + 1 < argc) *dst = argv[++i]; };
    if (k == "--model") next(&model);
    else if (k == "--weights") next(&weights);
    else if (k == "--scales") next(&scales);
    else if (k == "--input") next(&input);
    else if (k == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (k == "--ram") use_mmap = false;
    else if (k == "--mmap") use_mmap = true;
  }

  GlobalLogConfig().level = LogLevel::kWarn;

  Graph g;
  Status s = LoadModelJson(model, &g, {});
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 2; }

  WeightStore ws;
  s = use_mmap ? ws.MMapFromFiles(weights, scales) : ws.LoadFromFiles(weights, scales);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 3; }

  MemoryPlanner planner;
  PlanResult plan;
  s = planner.Plan(g, &plan);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 4; }

  Arena arena;
  arena.Reserve(plan.peak_arena_bytes);

  Executor ex;
  RunContext ctx;
  s = ex.Bind(g, arena, &ctx);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 5; }

  s = BindWeightsByName(g, ws, &ctx);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 6; }

  int in_tid=-1, out_tid=-1;
  PickIO(g, &in_tid, &out_tid);

  // Input
  std::vector<uint8_t> rgb;
  s = ReadFileToBytes(input, &rgb);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 7; }

  const Tensor& in_t = g.tensor(in_tid);
  PreprocessOptions popt;
  popt.H = in_t.shape.size() >= 4 ? in_t.shape[2] : 224;
  popt.W = in_t.shape.size() >= 4 ? in_t.shape[3] : 224;
  popt.nchw = true;
  popt.out_q.scale = in_t.q.scale;
  popt.out_q.zero  = in_t.q.zero;

  std::vector<int8_t> in_i8;
  s = PreprocessRGBU8ToI8(rgb.data(), rgb.size(), &in_i8, popt);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 8; }
  std::memcpy(ctx.tensor_ptrs[(size_t)in_tid], in_i8.data(), in_i8.size());

  // Warmup
  for (int i = 0; i < 5; ++i) {
    s = ex.Run(g, ctx);
    if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 9; }
  }

  uint64_t t0 = NowMicros();
  for (int i = 0; i < iters; ++i) {
    s = ex.Run(g, ctx);
    if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 10; }
  }
  uint64_t t1 = NowMicros();

  double avg_us = double(t1 - t0) / double(iters);
  std::cout << "iters=" << iters << " avg_us=" << avg_us
            << " peak_arena_bytes=" << plan.peak_arena_bytes
            << " rss=" << CurrentRSSBytes()
            << " peak_rss=" << PeakRSSBytes()
            << "\n";
  return 0;
}

