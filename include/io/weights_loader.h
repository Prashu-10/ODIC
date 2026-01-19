#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/status.h"
#include "core/quant.h"
#include "io/mmap.h"

namespace aln {

// Simple weight store: layer_name -> pointers.
// You can evolve this to structured per-op blobs later.
struct WeightBlob {
  const int8_t* w_i8 = nullptr;
  const int32_t* b_i32 = nullptr;
  size_t w_bytes = 0;
  size_t b_bytes = 0;

  PerChannelQuant w_q;  // per output channel (scales/zeros)
};

class WeightStore {
 public:
  // Load fully into RAM
  Status LoadFromFiles(const std::string& weights_bin, const std::string& scales_bin);

  // Memory-map weights (scales can be mmap or RAM; start simple)
  Status MMapFromFiles(const std::string& weights_bin, const std::string& scales_bin);

  void Clear();

  // Lookup by key (e.g., "conv1", "fc6"). You define keys in alexnet.json.
  const WeightBlob* Get(const std::string& key) const;

 private:
  // If mmap mode:
  MMapFile weights_map_;
  MMapFile scales_map_;

  // If RAM mode:
  std::vector<uint8_t> weights_ram_;
  std::vector<uint8_t> scales_ram_;

  std::unordered_map<std::string, WeightBlob> blobs_;
};

}  // namespace aln

