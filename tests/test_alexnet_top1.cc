#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "core/logging.h"
#include "runtime/arena.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/memory_planner.h"
#include "ops/fc.h"
#include "ops/softmax.h"

#define TASSERT(cond) \
  do { \
    if (!(cond)) { \
      std::cerr << "ASSERT FAIL: " #cond " @ " << __FILE__ << ":" << __LINE__ << "\n"; \
      return 1; \
    } \
  } while (0)

static int ArgMax(const float* x, int n) {
  int best = 0;
  float bv = x[0];
  for (int i = 1; i < n; ++i) {
    if (x[i] > bv) { bv = x[i]; best = i; }
  }
  return best;
}

int main() {
  using namespace aln;

  GlobalLogConfig().level = LogLevel::kWarn;

  // Toy model:
  // input i8 [1,4]
  // fc (W i8 [3,4], b i32 [3]) -> logits i8 [1,3]
  // softmax -> prob f32 [1,3]
  Graph g;

  Tensor in;
  in.name="input";
  in.shape={1,4};
  in.dtype=DType::kI8;
  in.q.scale=1.0f; in.q.zero=0;
  in.RecomputeBytes();
  int tid_in = g.AddTensor(in);

  Tensor w;
  w.name="fc_w";
  w.shape={3,4};
  w.dtype=DType::kI8;
  w.q.scale=1.0f; w.q.zero=0;
  w.is_weight=true;
  w.RecomputeBytes();
  int tid_w = g.AddTensor(w);

  Tensor b;
  b.name="fc_b";
  b.shape={3};
  b.dtype=DType::kI32;
  b.is_weight=true;
  b.RecomputeBytes();
  int tid_b = g.AddTensor(b);

  Tensor logits;
  logits.name="logits";
  logits.shape={1,3};   // will be set by Infer too
  logits.dtype=DType::kI8;
  logits.q.scale=1.0f; logits.q.zero=0;
  logits.RecomputeBytes();
  int tid_logits = g.AddTensor(logits);

  Tensor prob;
  prob.name="prob";
  prob.shape={1,3};
  prob.dtype=DType::kF32;
  prob.RecomputeBytes();
  int tid_prob = g.AddTensor(prob);

  // FC params: output quant = identity for exactness
  FCParams fcp;
  fcp.out_scale = 1.0f;
  fcp.out_zero  = 0;
  fcp.fuse_relu = false;

  {
    NodeIO io;
    io.inputs = {tid_in, tid_w, tid_b};
    io.outputs = {tid_logits};
    g.AddOp(std::make_unique<FullyConnectedOp>(tid_in, tid_w, tid_b, tid_logits, fcp), io);
  }
  {
    NodeIO io;
    io.inputs = {tid_logits};
    io.outputs = {tid_prob};
    g.AddOp(std::make_unique<SoftmaxOp>(tid_logits, tid_prob), io);
  }

  Status s = g.InferAll();
  TASSERT(s.ok());

  MemoryPlanner planner;
  PlanResult plan;
  s = planner.Plan(g, &plan);
  TASSERT(s.ok());

  Arena arena;
  arena.Reserve(plan.peak_arena_bytes);

  Executor ex;
  RunContext ctx;
  s = ex.Bind(g, arena, &ctx);
  TASSERT(s.ok());

  // Bind weights manually (because Bind() skips is_weight tensors).
  // Choose weights so class 2 becomes top1.
  // W (3x4):
  // c0: [1,0,0,0]
  // c1: [0,1,0,0]
  // c2: [0,0,1,1]
  const int8_t Wdata[12] = {
    1,0,0,0,
    0,1,0,0,
    0,0,1,1
  };
  const int32_t Bdata[3] = {0,0,0};

  ctx.tensor_ptrs[(size_t)tid_w] = (void*)Wdata;
  ctx.tensor_ptrs[(size_t)tid_b] = (void*)Bdata;

  // Input x = [1, 2, 3, 4]
  int8_t* in_ptr = static_cast<int8_t*>(ctx.tensor_ptrs[(size_t)tid_in]);
  TASSERT(in_ptr != nullptr);
  const int8_t X[4] = {1,2,3,4};
  std::memcpy(in_ptr, X, sizeof(X));

  s = ex.Run(g, ctx);
  TASSERT(s.ok());

  // Validate softmax
  const float* p = static_cast<const float*>(ctx.tensor_ptrs[(size_t)tid_prob]);
  TASSERT(p != nullptr);

  float sum = p[0] + p[1] + p[2];
  TASSERT(std::fabs(sum - 1.0f) < 1e-4f);
  TASSERT(p[0] >= 0.0f && p[0] <= 1.0f);
  TASSERT(p[1] >= 0.0f && p[1] <= 1.0f);
  TASSERT(p[2] >= 0.0f && p[2] <= 1.0f);

  // logits should be:
  // c0 = 1
  // c1 = 2
  // c2 = 3+4=7  => top1 = 2
  int top1 = ArgMax(p, 3);
  TASSERT(top1 == 2);

  std::cout << "PASS test_alexnet_top1\n";
  return 0;
}

