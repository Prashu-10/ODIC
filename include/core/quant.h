#pragma once
#include <cstdint>
#include <vector>

namespace aln {

// Symmetric by default (zero=0). If you need asymmetric, set zero != 0.
struct QuantParam {
  float scale = 1.0f;
  int32_t zero = 0;
};

struct PerChannelQuant {
  // Per output channel scales / zeros for weights.
  std::vector<float> scales;
  std::vector<int32_t> zeros;  // usually all 0 for symmetric
};

struct RequantizeSpec {
  QuantParam in;
  QuantParam out;
};

inline int8_t RequantizeI32ToI8(int32_t x, float multiplier, int32_t zp_out) {
  // reference path: round-to-nearest. multiplier typically = (in_scale * w_scale) / out_scale
  float y = static_cast<float>(x) * multiplier + static_cast<float>(zp_out);
  int32_t r = static_cast<int32_t>(y >= 0 ? (y + 0.5f) : (y - 0.5f));
  if (r < -128) r = -128;
  if (r > 127) r = 127;
  return static_cast<int8_t>(r);
}

}  // namespace aln

