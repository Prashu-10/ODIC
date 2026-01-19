#include <cstring>
#include <iostream>
#include <vector>

#include "core/logging.h"
#include "runtime/arena.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/memory_planner.h"
#include "ops/relu.h"
#include "ops/reshape.h"

#define TASSERT(cond) \
  do { \
    if (!(cond)) { \
      std::cerr << "ASSERT FAIL: " #cond " @ " << __FILE__ << ":" << __LINE__ << "\n"; \
      return 1; \
    } \
  } while (0)

int main() {
  using namespace aln;

  GlobalLogConfig().level = LogLevel::kWarn;

  // Build a simple graph:
  // input(i8) -> relu1(i8, in-place) -> relu2(i8, in-place) -> reshape(view) -> out
  Graph g;

  Tensor x;
  x.name = "input";
  x.shape = {1, 16};
  x.dtype = DType::kI8;
  x.q.scale = 0.02f;
  x.q.zero = 0;
  x.is_weight = false;
  x.RecomputeBytes();
  const int tid_x = g.AddTensor(x);

  Tensor t1 = x; t1.name = "t1";
  const int tid_t1 = g.AddTensor(t1);

  Tensor t2 = x; t2.name = "t2";
  const int tid_t2 = g.AddTensor(t2);

  Tensor out = x; out.name = "out";
  const int tid_out = g.AddTensor(out);

  // ops
  {
    NodeIO io;
    io.inputs = {tid_x};
    io.outputs = {tid_t1};
    g.AddOp(std::make_unique<ReLUOp>(tid_x, tid_t1), io);
  }
  {
    NodeIO io;
    io.inputs = {tid_t1};
    io.outputs = {tid_t2};
    g.AddOp(std::make_unique<ReLUOp>(tid_t1, tid_t2), io);
  }
  {
    NodeIO io;
    io.inputs = {tid_t2};
    io.outputs = {tid_out};
    g.AddOp(std::make_unique<ReshapeOp>(tid_t2, tid_out, std::vector<int>{1, 16}), io);
  }

  Status s = g.InferAll();
  TASSERT(s.ok());

  MemoryPlanner planner;
  PlanResult plan;
  s = planner.Plan(g, &plan);
  TASSERT(s.ok());
  TASSERT(plan.peak_arena_bytes > 0);

  // Naive upper bound: if all non-weight tensors were allocated separately.
  size_t naive = 0;
  for (size_t i = 0; i < g.num_tensors(); ++i) {
    const Tensor& t = g.tensor((int)i);
    if (!t.is_weight) naive += t.bytes;
  }
  // Peak should be <= naive (with in-place ops, often much smaller)
  TASSERT(plan.peak_arena_bytes <= naive);

  Arena arena;
  arena.Reserve(plan.peak_arena_bytes);

  Executor ex;
  RunContext ctx;
  s = ex.Bind(g, arena, &ctx);
  TASSERT(s.ok());

  // Fill input
  int8_t* in_ptr = static_cast<int8_t*>(ctx.tensor_ptrs[(size_t)tid_x]);
  TASSERT(in_ptr != nullptr);
  for (int i = 0; i < 16; ++i) in_ptr[i] = (int8_t)(i - 8);

  // Run
  s = ex.Run(g, ctx);
  TASSERT(s.ok());

  // Verify output exists and is relu applied twice => same as once
  int8_t* out_ptr = static_cast<int8_t*>(ctx.tensor_ptrs[(size_t)tid_out]);
  TASSERT(out_ptr != nullptr);
  for (int i = 0; i < 16; ++i) {
    const int8_t v = (int8_t)(i - 8);
    const int8_t exp = (v < 0) ? 0 : v;
    TASSERT(out_ptr[i] == exp);
  }

  std::cout << "PASS test_planner (peak_arena_bytes=" << plan.peak_arena_bytes
            << ", naive=" << naive << ")\n";
  return 0;
}

