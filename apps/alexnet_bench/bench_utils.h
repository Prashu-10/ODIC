#pragma once

#include <cstdint>
#include <string>

namespace aln::app {

// Monotonic time in microseconds (POSIX).
uint64_t NowMicros();

// Best-effort RSS (resident set size) in bytes. Returns 0 if unsupported.
uint64_t CurrentRSSBytes();

// Peak RSS if available; else 0.
uint64_t PeakRSSBytes();

// Read whole file to bytes (small helper for bench only).
bool ReadFile(const std::string& path, std::string* out);

}  // namespace aln::app

