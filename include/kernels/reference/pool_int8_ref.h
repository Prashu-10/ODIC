#pragma once
#include <cstdint>

namespace aln::ref {

void MaxPool2DInt8Ref(
    const int8_t* in, int8_t* out,
    int N, int C, int H, int W,
    int OH, int OW,
    int kH, int kW,
    int sH, int sW,
    int pT, int pL, int pB, int pR);

}  // namespace aln::ref

