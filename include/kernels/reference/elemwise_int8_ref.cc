#include "kernels/reference/elemwise_int8_ref.h"

#include <cstddef>
#include <cstdint>

namespace aln::ref {

void ReLUInplaceInt8Ref(int8_t* data, size_t n, int32_t zero_point) {
  const int8_t zp = (zero_point < -128) ? -128 : (zero_point > 127) ? 127 : static_cast<int8_t>(zero_point);
  for (size_t i = 0; i < n; ++i) {
    if (data[i] < zp) data[i] = zp;
  }
}

}  // namespace aln::ref

