#pragma once
#include <cstdint>
#include "core/status.h"
#include "runtime/op.h"

namespace aln {

struct FCParams {
  float out_scale = 1.0f;
  int32_t out_zero = 0;
  bool fuse_relu = false;
};

class FullyConnectedOp final : public Op {
 public:
  FullyConnectedOp(int in, int w, int b, int out, FCParams p);

  const char* Type() const override { return "FullyConnected"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;

 private:
  int in_, w_, b_, out_;
  FCParams p_;
};

}  // namespace aln

