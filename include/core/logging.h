#pragma once
#include <cstdarg>
#include <cstdint>

namespace aln {

enum class LogLevel : uint8_t { kError = 0, kWarn = 1, kInfo = 2, kDebug = 3 };

struct LogConfig {
  LogLevel level = LogLevel::kInfo;
  bool stderr_only = true;
};

LogConfig& GlobalLogConfig();
void Logf(LogLevel lvl, const char* file, int line, const char* fmt, ...);

}  // namespace aln

#define ALN_LOGE(...) ::aln::Logf(::aln::LogLevel::kError, __FILE__, __LINE__, __VA_ARGS__)
#define ALN_LOGW(...) ::aln::Logf(::aln::LogLevel::kWarn,  __FILE__, __LINE__, __VA_ARGS__)
#define ALN_LOGI(...) ::aln::Logf(::aln::LogLevel::kInfo,  __FILE__, __LINE__, __VA_ARGS__)
#define ALN_LOGD(...) ::aln::Logf(::aln::LogLevel::kDebug, __FILE__, __LINE__, __VA_ARGS__)

