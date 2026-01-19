#include "runtime/memory_planner.h"

#include <algorithm>
#include <unordered_map>

#include "core/logging.h"
#include "core/utils.h"

namespace aln {

static inline bool IsAllocatable(const Tensor& t) {
  return !t.is_weight && !t.is_constant && t.bytes > 0;
}

Status MemoryPlanner::Plan(Graph& g, PlanResult* out) {
  if (!out) return Status(StatusCode::kInvalidArgument, "PlanResult out is null");

  const auto& order = g.exec_order().empty()
                          ? (g.SetExecOrder([](size_t n) {
                               std::vector<int> v(n);
                               for (size_t i = 0; i < n; ++i) v[i] = static_cast<int>(i);
                               return v;
                             }(g.num_ops())),
                             g.exec_order())
                          : g.exec_order();

  out->life.assign(g.num_tensors(), LifeRange{});

  // Initialize
  for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
    out->life[tid].birth = -1;
    out->life[tid].death = -1;
  }

  // Compute birth/death
  for (int step = 0; step < (int)order.size(); ++step) {
    const int oi = order[(size_t)step];
    const auto& io = g.io(oi);

    for (int t : io.outputs) {
      if (t < 0) continue;
      auto& lr = out->life[(size_t)t];
      if (lr.birth < 0) lr.birth = step;
      // if produced multiple times, keep earliest birth
    }
    for (int t : io.inputs) {
      if (t < 0) continue;
      auto& lr = out->life[(size_t)t];
      lr.death = std::max(lr.death, step);
    }
    // Also treat outputs as "alive" at least at creation step
    for (int t : io.outputs) {
      if (t < 0) continue;
      auto& lr = out->life[(size_t)t];
      lr.death = std::max(lr.death, step);
    }
  }

  // Free-list allocator (best-fit)
  std::vector<Block> free_list;
  size_t arena_top = 0;
  const size_t A = out->alignment;

  // Convenience: collect tensors that die at each step to avoid O(T*steps) scanning
  std::vector<std::vector<int>> dies_at(order.size());
  for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
    int d = out->life[tid].death;
    if (d >= 0 && (size_t)d < dies_at.size()) dies_at[(size_t)d].push_back((int)tid);
  }

  for (int step = 0; step < (int)order.size(); ++step) {
    // Reclaim tensors whose last use is this step
    for (int tid : dies_at[(size_t)step]) {
      Tensor& t = g.tensor(tid);
      if (!IsAllocatable(t)) continue;
      free_list.push_back(Block{t.arena_offset, AlignUp(t.bytes, A)});
    }

    // Allocate outputs at this step
    const int oi = order[(size_t)step];
    const auto& io = g.io(oi);

    for (int out_tid : io.outputs) {
      if (out_tid < 0) continue;
      Tensor& t = g.tensor(out_tid);
      if (!IsAllocatable(t)) continue;

      // If already assigned (e.g., shared/alias), skip
      if (t.bytes > 0 && t.arena_offset != 0) {
        // Note: offset 0 is valid; so we can't use that to check assignment.
        // We instead check a separate map, but keep it simple: reassign always.
      }

      const size_t need = AlignUp(t.bytes, A);

      // Best-fit
      int best_i = -1;
      size_t best_sz = 0;
      for (int i = 0; i < (int)free_list.size(); ++i) {
        if (free_list[(size_t)i].size >= need) {
          if (best_i < 0 || free_list[(size_t)i].size < best_sz) {
            best_i = i;
            best_sz = free_list[(size_t)i].size;
          }
        }
      }

      if (best_i >= 0) {
        t.arena_offset = free_list[(size_t)best_i].off;
        // Remove the block (simple). You can split remainder later.
        free_list.erase(free_list.begin() + best_i);
      } else {
        t.arena_offset = AlignUp(arena_top, A);
        arena_top = t.arena_offset + need;
      }
    }
  }

  out->peak_arena_bytes = arena_top;

  ALN_LOGI("Memory plan done: peak_arena_bytes=%zu", out->peak_arena_bytes);
  return Status::Ok();
}

}  // namespace aln

