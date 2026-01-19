#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/dtype.h"
#include "core/quant.h"
#include "core/utils.h"

namespace aln {

struct Tensor {
  std::string name;
  std::vector<int> shape;   // e.g., NCHW
  DType dtype = DType::kI8;

  // Quant for activations (per-tensor). For weights use per-channel in WeightBlob.
  QuantParam q;

  // Runtime memory planning (activations/scratch). For weights, use WeightStore.
  size_t bytes = 0;
  size_t arena_offset = 0;

  bool is_weight = false;     // true => not allocated in activation arena
  bool is_constant = false;   // e.g., fixed buffers

  void RecomputeBytes() { bytes = Numel(shape) * DTypeSize(dtype); }
};

}  // namespace aln

