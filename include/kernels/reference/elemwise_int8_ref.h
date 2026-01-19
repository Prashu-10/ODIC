#pragma once
#include <cstddef>
#include <cstdint>

namespace aln::ref {

void ReLUInplaceInt8Ref(int8_t* data, size_t n, int32_t zero_point);

}  // namespace aln::ref

