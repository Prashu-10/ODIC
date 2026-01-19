#include "apps/alexnet_bench/bench_utils.h"

#include <cstdio>
#include <cstring>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace aln::app {

uint64_t NowMicros() {
#if defined(_WIN32)
  static LARGE_INTEGER freq;
  static bool inited = false;
  if (!inited) { QueryPerformanceFrequency(&freq); inited = true; }
  LARGE_INTEGER t;
  QueryPerformanceCounter(&t);
  return (uint64_t)((t.QuadPart * 1000000ull) / (uint64_t)freq.QuadPart);
#else
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return (uint64_t)tv.tv_sec * 1000000ull + (uint64_t)tv.tv_usec;
#endif
}

uint64_t CurrentRSSBytes() {
#if defined(_WIN32)
  return 0;
#elif defined(__APPLE__)
  // macOS: getrusage ru_maxrss is in bytes? actually macOS returns bytes, Linux returns KB.
  struct rusage r;
  if (getrusage(RUSAGE_SELF, &r) != 0) return 0;
  return (uint64_t)r.ru_maxrss;
#else
  // Linux: /proc/self/statm
  FILE* f = std::fopen("/proc/self/statm", "r");
  if (!f) return 0;
  long pages = 0;
  if (std::fscanf(f, "%*s %ld", &pages) != 1) { std::fclose(f); return 0; }
  std::fclose(f);
  long page_size = sysconf(_SC_PAGESIZE);
  return (uint64_t)pages * (uint64_t)page_size;
#endif
}

uint64_t PeakRSSBytes() {
#if defined(_WIN32)
  return 0;
#else
  struct rusage r;
  if (getrusage(RUSAGE_SELF, &r) != 0) return 0;
#if defined(__APPLE__)
  // macOS ru_maxrss already in bytes
  return (uint64_t)r.ru_maxrss;
#else
  // Linux ru_maxrss in KB
  return (uint64_t)r.ru_maxrss * 1024ull;
#endif
#endif
}

bool ReadFile(const std::string& path, std::string* out) {
  if (!out) return false;
  out->clear();
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz < 0) { std::fclose(f); return false; }
  out->resize((size_t)sz);
  if (sz > 0) {
    size_t n = std::fread(&(*out)[0], 1, (size_t)sz, f);
    if (n != (size_t)sz) { std::fclose(f); return false; }
  }
  std::fclose(f);
  return true;
}

}  // namespace aln::app

