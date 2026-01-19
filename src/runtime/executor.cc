#include "runtime/executor.h"

#include "core/logging.h"
#include "core/utils.h"

namespace aln {

Status Executor::Bind(Graph& g, Arena& arena, RunContext* ctx) {
  if (!ctx) return Status(StatusCode::kInvalidArgument, "RunContext is null");
  ctx->arena = &arena;
  ctx->scratch = scratch_;
  ctx->scratch_bytes = scratch_bytes_;
  ctx->tensor_ptrs.assign(g.num_tensors(), nullptr);

  uint8_t* base = arena.base();
  const size_t cap = arena.capacity();

  for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
    Tensor& t = g.tensor((int)tid);
    if (t.is_weight) continue;     // weights bound later via WeightStore
    if (t.is_constant) continue;   // constants can be handled separately
    if (t.bytes == 0) continue;

    const size_t off = t.arena_offset;
    const size_t end = off + t.bytes;
    if (end > cap) {
      return Status(StatusCode::kOutOfMemory, "Arena too small for tensor allocations");
    }
    ctx->tensor_ptrs[tid] = base + off;
  }

  return Status::Ok();
}

Status Executor::Run(Graph& g, RunContext& ctx) {
  const auto& order = g.exec_order().empty()
                          ? (g.SetExecOrder([](size_t n) {
                               std::vector<int> v(n);
                               for (size_t i = 0; i < n; ++i) v[i] = static_cast<int>(i);
                               return v;
                             }(g.num_ops())),
                             g.exec_order())
                          : g.exec_order();

  for (int oi : order) {
    Op& op = g.op(oi);
    Status s = op.Run(g, ctx);
    if (!s.ok()) {
      ALN_LOGE("Op failed: idx=%d type=%s err=%s", oi, op.Type(), s.ToString().c_str());
      return s;
    }
  }
  return Status::Ok();
}

}  // namespace aln

