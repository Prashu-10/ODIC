#pragma once
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/status.h"
#include "runtime/arena.h"
#include "runtime/graph.h"

namespace aln {

struct RunContext {
  Arena* arena = nullptr;

  // Optional shared scratch (workspace), reused across ops.
  uint8_t* scratch = nullptr;
  size_t scratch_bytes = 0;

  // Tensor data pointers resolved at runtime for each tensor id.
  // For weights, your WeightStore can provide a pointer (not included here yet).
  std::vector<void*> tensor_ptrs;
};

class Executor {
 public:
  Executor() = default;

  // Provide external scratch buffer (optional).
  void SetScratch(uint8_t* ptr, size_t bytes) { scratch_ = ptr; scratch_bytes_ = bytes; }

  // Binds activation arena pointers using tensor.arena_offset.
  Status Bind(Graph& g, Arena& arena, RunContext* ctx);

  // Runs in g.exec_order().
  Status Run(Graph& g, RunContext& ctx);

 private:
  uint8_t* scratch_ = nullptr;
  size_t scratch_bytes_ = 0;
};

}  // namespace aln

