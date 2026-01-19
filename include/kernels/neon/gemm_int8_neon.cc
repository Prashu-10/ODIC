#include "kernels/neon/gemm_int8_neon.h"

namespace aln::neon {

void GemmInt8Neon(
    const int8_t*, const int8_t*, const int32_t*, int8_t*,
    int, int, int,
    float, int32_t,
    const float*, const int32_t*,
    float, int32_t,
    bool) {
  // TODO: implement NEON optimized kernel
}

}  // namespace aln::neon

