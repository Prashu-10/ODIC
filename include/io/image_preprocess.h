#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/status.h"
#include "core/quant.h"

namespace aln {

// Input is raw uint8 RGB (H*W*3). Output is int8 NCHW or NHWC as you decide.
// Start with NCHW because kernels above assume NCHW.
struct PreprocessOptions {
  int H = 224;
  int W = 224;
  bool nchw = true;

  // Normalize: (x - mean) / std, then quantize.
  float mean[3] = {123.675f, 116.28f, 103.53f};
  float std[3]  = {58.395f, 57.12f, 57.375f};

  QuantParam out_q;  // scale/zero for output activation
};

Status PreprocessRGBU8ToI8(
    const uint8_t* rgb_u8, size_t nbytes,
    std::vector<int8_t>* out_i8,
    const PreprocessOptions& opt);

}  // namespace aln

