#include "io/model_loader.h"

#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "core/logging.h"
#include "io/tensor_io.h"
#include "ops/conv2d.h"
#include "ops/fc.h"
#include "ops/lrn.h"
#include "ops/maxpool2d.h"
#include "ops/relu.h"
#include "ops/reshape.h"
#include "ops/softmax.h"

namespace aln {

static inline bool StartsWithAt(const std::string& s, const char* p, size_t pos) {
  const size_t n = std::strlen(p);
  return pos + n <= s.size() && s.compare(pos, n, p) == 0;
}

static size_t FindMatching(const std::string& s, size_t open_pos, char open_c, char close_c) {
  int depth = 0;
  bool in_str = false;
  for (size_t i = open_pos; i < s.size(); ++i) {
    char c = s[i];
    if (c == '"' && (i == 0 || s[i - 1] != '\\')) in_str = !in_str;
    if (in_str) continue;
    if (c == open_c) depth++;
    if (c == close_c) depth--;
    if (depth == 0) return i;
  }
  return std::string::npos;
}

static std::string GetStringField(const std::string& obj, const std::string& key) {
  const std::string pat = "\"" + key + "\"";
  size_t p = obj.find(pat);
  if (p == std::string::npos) return "";
  p = obj.find(':', p + pat.size());
  if (p == std::string::npos) return "";
  p++;
  while (p < obj.size() && std::isspace((unsigned char)obj[p])) p++;
  if (p >= obj.size() || obj[p] != '"') return "";
  size_t q = obj.find('"', p + 1);
  while (q != std::string::npos && obj[q - 1] == '\\') q = obj.find('"', q + 1);
  if (q == std::string::npos) return "";
  return obj.substr(p + 1, q - (p + 1));
}

static bool GetBoolField(const std::string& obj, const std::string& key, bool defv) {
  const std::string pat = "\"" + key + "\"";
  size_t p = obj.find(pat);
  if (p == std::string::npos) return defv;
  p = obj.find(':', p + pat.size());
  if (p == std::string::npos) return defv;
  p++;
  while (p < obj.size() && std::isspace((unsigned char)obj[p])) p++;
  if (StartsWithAt(obj, "true", p)) return true;
  if (StartsWithAt(obj, "false", p)) return false;
  return defv;
}

static int GetIntField(const std::string& obj, const std::string& key, int defv) {
  const std::string pat = "\"" + key + "\"";
  size_t p = obj.find(pat);
  if (p == std::string::npos) return defv;
  p = obj.find(':', p + pat.size());
  if (p == std::string::npos) return defv;
  p++;
  while (p < obj.size() && std::isspace((unsigned char)obj[p])) p++;
  char* endp = nullptr;
  long v = std::strtol(obj.c_str() + p, &endp, 10);
  if (endp == obj.c_str() + p) return defv;
  return (int)v;
}

static float GetFloatField(const std::string& obj, const std::string& key, float defv) {
  const std::string pat = "\"" + key + "\"";
  size_t p = obj.find(pat);
  if (p == std::string::npos) return defv;
  p = obj.find(':', p + pat.size());
  if (p == std::string::npos) return defv;
  p++;
  while (p < obj.size() && std::isspace((unsigned char)obj[p])) p++;
  char* endp = nullptr;
  float v = std::strtof(obj.c_str() + p, &endp);
  if (endp == obj.c_str() + p) return defv;
  return v;
}

static std::vector<int> GetIntArrayField(const std::string& obj, const std::string& key) {
  const std::string pat = "\"" + key + "\"";
  size_t p = obj.find(pat);
  if (p == std::string::npos) return {};
  p = obj.find('[', p + pat.size());
  if (p == std::string::npos) return {};
  size_t q = FindMatching(obj, p, '[', ']');
  if (q == std::string::npos) return {};
  const std::string inner = obj.substr(p + 1, q - p - 1);

  std::vector<int> out;
  size_t i = 0;
  while (i < inner.size()) {
    while (i < inner.size() && (std::isspace((unsigned char)inner[i]) || inner[i] == ',')) i++;
    if (i >= inner.size()) break;
    char* endp = nullptr;
    long v = std::strtol(inner.c_str() + i, &endp, 10);
    if (endp == inner.c_str() + i) break;
    out.push_back((int)v);
    i = static_cast<size_t>(endp - inner.c_str());
  }
  return out;
}

static DType ParseDType(const std::string& s) {
  if (s == "i8") return DType::kI8;
  if (s == "u8") return DType::kU8;
  if (s == "i16") return DType::kI16;
  if (s == "i32") return DType::kI32;
  if (s == "f32") return DType::kF32;
  return DType::kI8;
}

static std::vector<std::string> SplitObjectsInArray(const std::string& json, const std::string& array_key) {
  std::vector<std::string> objs;
  const std::string pat = "\"" + array_key + "\"";
  size_t p = json.find(pat);
  if (p == std::string::npos) return objs;
  p = json.find('[', p + pat.size());
  if (p == std::string::npos) return objs;
  size_t end = FindMatching(json, p, '[', ']');
  if (end == std::string::npos) return objs;

  size_t i = p + 1;
  while (i < end) {
    while (i < end && std::isspace((unsigned char)json[i])) i++;
    if (i >= end) break;
    if (json[i] != '{') { i++; continue; }
    size_t j = FindMatching(json, i, '{', '}');
    if (j == std::string::npos || j > end) break;
    objs.push_back(json.substr(i, j - i + 1));
    i = j + 1;
  }
  return objs;
}

Status LoadModelJson(const std::string& json_path, Graph* g, const ModelLoadOptions& opt) {
  (void)opt;
  if (!g) return Status(StatusCode::kInvalidArgument, "Graph is null");

  std::vector<uint8_t> bytes;
  Status s = ReadFileToBytes(json_path, &bytes);
  if (!s.ok()) return s;

  const std::string json(reinterpret_cast<const char*>(bytes.data()), bytes.size());

  const std::string fmt = GetStringField(json, "format");
  if (fmt != "aln_graph_v1") {
    return Status(StatusCode::kInvalidArgument, "model format must be aln_graph_v1");
  }

  // Tensors
  auto tensor_objs = SplitObjectsInArray(json, "tensors");
  if (tensor_objs.empty()) return Status(StatusCode::kInvalidArgument, "no tensors found");

  for (const auto& tobj : tensor_objs) {
    Tensor t;
    t.name = GetStringField(tobj, "name");
    t.shape = GetIntArrayField(tobj, "shape");
    t.dtype = ParseDType(GetStringField(tobj, "dtype"));
    t.is_weight = GetBoolField(tobj, "is_weight", false);
    t.is_constant = GetBoolField(tobj, "is_constant", false);
    t.q.scale = GetFloatField(tobj, "q_scale", 1.0f);
    t.q.zero = GetIntField(tobj, "q_zero", 0);
    t.RecomputeBytes();

    if (t.name.empty() || t.shape.empty()) {
      return Status(StatusCode::kInvalidArgument, "tensor requires name and shape");
    }
    g->AddTensor(t);
  }

  // Ops
  auto op_objs = SplitObjectsInArray(json, "ops");
  if (op_objs.empty()) return Status(StatusCode::kInvalidArgument, "no ops found");

  for (const auto& oobj : op_objs) {
    const std::string type = GetStringField(oobj, "type");
    std::vector<int> inputs = GetIntArrayField(oobj, "inputs");
    std::vector<int> outputs = GetIntArrayField(oobj, "outputs");
    if (outputs.empty()) return Status(StatusCode::kInvalidArgument, "op missing outputs");

    NodeIO io;
    io.inputs = inputs;
    io.outputs = outputs;

    if (type == "ReLU") {
      if (inputs.size() != 1 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "ReLU expects 1 in/1 out");
      }
      g->AddOp(std::make_unique<ReLUOp>(inputs[0], outputs[0]), io);

    } else if (type == "Reshape") {
      if (inputs.size() != 1 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "Reshape expects 1 in/1 out");
      }
      std::vector<int> ns = GetIntArrayField(oobj, "new_shape");
      if (ns.empty()) return Status(StatusCode::kInvalidArgument, "Reshape missing new_shape");
      g->AddOp(std::make_unique<ReshapeOp>(inputs[0], outputs[0], ns), io);

    } else if (type == "MaxPool2D") {
      if (inputs.size() != 1 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "MaxPool2D expects 1 in/1 out");
      }
      MaxPool2DParams p;
      p.kernel_h = GetIntField(oobj, "kernel_h", 2);
      p.kernel_w = GetIntField(oobj, "kernel_w", 2);
      p.stride_h = GetIntField(oobj, "stride_h", 2);
      p.stride_w = GetIntField(oobj, "stride_w", 2);
      p.pad_t = GetIntField(oobj, "pad_t", 0);
      p.pad_l = GetIntField(oobj, "pad_l", 0);
      p.pad_b = GetIntField(oobj, "pad_b", 0);
      p.pad_r = GetIntField(oobj, "pad_r", 0);
      g->AddOp(std::make_unique<MaxPool2DOp>(inputs[0], outputs[0], p), io);

    } else if (type == "Conv2D") {
      if (inputs.size() != 3 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "Conv2D expects 3 in/1 out");
      }
      Conv2DParams p;
      p.stride_h = GetIntField(oobj, "stride_h", 1);
      p.stride_w = GetIntField(oobj, "stride_w", 1);
      p.pad_t = GetIntField(oobj, "pad_t", 0);
      p.pad_l = GetIntField(oobj, "pad_l", 0);
      p.pad_b = GetIntField(oobj, "pad_b", 0);
      p.pad_r = GetIntField(oobj, "pad_r", 0);
      p.dilation_h = GetIntField(oobj, "dilation_h", 1);
      p.dilation_w = GetIntField(oobj, "dilation_w", 1);
      p.groups = GetIntField(oobj, "groups", 1);
      p.out_scale = GetFloatField(oobj, "out_scale", 1.0f);
      p.out_zero = GetIntField(oobj, "out_zero", 0);
      p.fuse_relu = GetBoolField(oobj, "fuse_relu", false);
      g->AddOp(std::make_unique<Conv2DOp>(inputs[0], inputs[1], inputs[2], outputs[0], p), io);

    } else if (type == "FC") {
      if (inputs.size() != 3 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "FC expects 3 in/1 out");
      }
      FCParams p;
      p.out_scale = GetFloatField(oobj, "out_scale", 1.0f);
      p.out_zero = GetIntField(oobj, "out_zero", 0);
      p.fuse_relu = GetBoolField(oobj, "fuse_relu", false);
      g->AddOp(std::make_unique<FullyConnectedOp>(inputs[0], inputs[1], inputs[2], outputs[0], p), io);

    } else if (type == "LRN") {
      if (inputs.size() != 1 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "LRN expects 1 in/1 out");
      }
      LRNParams p;
      p.local_size = GetIntField(oobj, "local_size", 5);
      p.alpha = GetFloatField(oobj, "alpha", 1e-4f);
      p.beta = GetFloatField(oobj, "beta", 0.75f);
      p.k = GetFloatField(oobj, "k", 2.0f);
      g->AddOp(std::make_unique<LRNOp>(inputs[0], outputs[0], p), io);

    } else if (type == "Softmax") {
      if (inputs.size() != 1 || outputs.size() != 1) {
        return Status(StatusCode::kInvalidArgument, "Softmax expects 1 in/1 out");
      }
      g->AddOp(std::make_unique<SoftmaxOp>(inputs[0], outputs[0]), io);

    } else {
      return Status(StatusCode::kInvalidArgument, std::string("unknown op type: ") + type);
    }
  }

  // Optional exec_order
  {
    auto eo = GetIntArrayField(json, "exec_order");
    if (!eo.empty()) g->SetExecOrder(std::move(eo));
  }

  s = g->InferAll();
  if (!s.ok()) return s;

  ALN_LOGI("Loaded model: tensors=%zu ops=%zu", g->num_tensors(), g->num_ops());
  return Status::Ok();
}

}  // namespace aln

