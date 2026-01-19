#include "io/tensor_io.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

namespace aln {

Status ReadFileToBytes(const std::string& path, std::vector<uint8_t>* out) {
  if (!out) return Status(StatusCode::kInvalidArgument, "ReadFileToBytes: out is null");

  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    return Status(StatusCode::kIOError,
                  "ReadFileToBytes: fopen failed: " + path + " err=" + std::string(std::strerror(errno)));
  }

  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);

  if (sz < 0) {
    std::fclose(f);
    return Status(StatusCode::kIOError, "ReadFileToBytes: ftell failed");
  }

  out->resize(static_cast<size_t>(sz));
  if (sz > 0) {
    size_t n = std::fread(out->data(), 1, static_cast<size_t>(sz), f);
    if (n != static_cast<size_t>(sz)) {
      std::fclose(f);
      return Status(StatusCode::kIOError,
                    "ReadFileToBytes: fread short read: " + path);
    }
  }

  std::fclose(f);
  return Status::Ok();
}

Status WriteBytesToFile(const std::string& path, const uint8_t* data, size_t n) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    return Status(StatusCode::kIOError,
                  "WriteBytesToFile: fopen failed: " + path + " err=" + std::string(std::strerror(errno)));
  }

  if (n > 0) {
    size_t w = std::fwrite(data, 1, n, f);
    if (w != n) {
      std::fclose(f);
      return Status(StatusCode::kIOError, "WriteBytesToFile: fwrite failed: " + path);
    }
  }

  std::fclose(f);
  return Status::Ok();
}

}  // namespace aln

