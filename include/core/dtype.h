#pragma once
#include <cstddef>
#include <cstdint>

namespace aln {

enum class DType : uint8_t {
  kI8,
  kU8,
  kI16,
  kI32,
  kF32,
};

inline constexpr const char* DTypeName(DType t) {
  switch (t) {
    case DType::kI8:  return "i8";
    case DType::kU8:  return "u8";
    case DType::kI16: return "i16";
    case DType::kI32: return "i32";
    case DType::kF32: return "f32";
  }
  return "unknown";
}

inline constexpr size_t DTypeSize(DType t) {
  switch (t) {
    case DType::kI8:  return 1;
    case DType::kU8:  return 1;
    case DType::kI16: return 2;
    case DType::kI32: return 4;
    case DType::kF32: return 4;
  }
  return 0;
}

}  // namespace aln

