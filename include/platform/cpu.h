#pragma once
#include <cstdint>

namespace aln {

int CpuLogicalCores();
void SetThreadAffinityMask(uint64_t /*mask*/);  // optional no-op on unsupported platforms

}  // namespace aln

