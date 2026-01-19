#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "core/status.h"

namespace aln {

class MMapFile {
 public:
  MMapFile() = default;
  ~MMapFile();

  Status OpenReadOnly(const std::string& path);
  void Close();

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  bool ok() const { return data_ != nullptr; }

 private:
  void* handle_ = nullptr;      // platform-specific
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace aln

