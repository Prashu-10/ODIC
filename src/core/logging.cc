#include "core/logging.h"

#include <cstdio>
#include <mutex>

namespace aln {

static LogConfig g_cfg;
static std::mutex g_mu;

LogConfig& GlobalLogConfig() { return g_cfg; }

static const char* LevelName(LogLevel lvl) {
  switch (lvl) {
    case LogLevel::kError: return "E";
    case LogLevel::kWarn:  return "W";
    case LogLevel::kInfo:  return "I";
    case LogLevel::kDebug: return "D";
  }
  return "?";
}

void Logf(LogLevel lvl, const char* file, int line, const char* fmt, ...) {
  // Fast filter
  if (static_cast<int>(lvl) > static_cast<int>(GlobalLogConfig().level)) return;

  std::lock_guard<std::mutex> lock(g_mu);

  std::fprintf(stderr, "[%s] %s:%d ", LevelName(lvl), file, line);

  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);

  std::fprintf(stderr, "\n");
  std::fflush(stderr);
}

}  // namespace aln

