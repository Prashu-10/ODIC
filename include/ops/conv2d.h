#pragma once
#include <cstdint>
#include <vector>

#include "core/status.h"
#include "runtime/op.h"

namespace aln {

// Conv2D (NCHW). Int8 activations, int8 weights, int32 accumulate, requant -> int8.
struct Conv2DParams {
  int stride_h = 1, stride_w = 1;
  int pad_t = 0, pad_l = 0, pad_b = 0, pad_r = 0;
  int dilation_h = 1, dilation_w = 1;
  int groups = 1;

  // Quant: output activation scale/zero (input scale is tensor.q, weights scale is per-channel in weights store).
  float out_scale = 1.0f;
  int32_t out_zero = 0;

  // Fused activation (optional)
  bool fuse_relu = false;
};

class Conv2DOp final : public Op {
 public:
  Conv2DOp(int in, int w, int b, int out, Conv2DParams p);

  const char* Type() const override { return "Conv2D"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;
  bool SupportsInplace() const override { return false; }

 private:
  int in_, w_, b_, out_;
  Conv2DParams p_;
};

}  // namespace aln

