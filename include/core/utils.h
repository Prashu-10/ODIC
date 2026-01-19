#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace aln {

inline constexpr size_t AlignUp(size_t x, size_t a) {
  return (x + (a - 1)) & ~(a - 1);
}

template <typename T>
inline constexpr T Clamp(T v, T lo, T hi) {
  return (v < lo) ? lo : (v > hi) ? hi : v;
}

inline size_t Numel(const std::vector<int>& shape) {
  if (shape.empty()) return 0;
  size_t n = 1;
  for (int d : shape) n *= static_cast<size_t>(d);
  return n;
}

inline bool SameShape(const std::vector<int>& a, const std::vector<int>& b) {
  return a == b;
}

}  // namespace aln

