#pragma once
#include <cstdint>

namespace aln {

uint64_t NowMicros();

struct ScopedTimer {
  const char* name;
  uint64_t start_us;
  explicit ScopedTimer(const char* n);
  ~ScopedTimer();
};

}  // namespace aln

