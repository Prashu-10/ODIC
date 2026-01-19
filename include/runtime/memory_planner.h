#pragma once
#include <cstddef>
#include <vector>

#include "core/status.h"
#include "runtime/arena.h"
#include "runtime/graph.h"

namespace aln {

struct LifeRange {
  int birth = -1;
  int death = -1;
};

struct PlanResult {
  size_t peak_arena_bytes = 0;
  size_t alignment = 64;
  std::vector<LifeRange> life;  // indexed by tensor id
};

class MemoryPlanner {
 public:
  explicit MemoryPlanner(size_t alignment = 64) : alignment_(alignment) {}

  // Computes lifetimes and assigns arena offsets for non-weight tensors.
  Status Plan(Graph& g, PlanResult* out);

  size_t alignment() const { return alignment_; }

 private:
  size_t alignment_ = 64;
};

}  // namespace aln

