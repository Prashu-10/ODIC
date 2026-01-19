#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/status.h"
#include "core/utils.h"

namespace aln {

struct Block {
  size_t off = 0;
  size_t size = 0;
};

class Arena {
 public:
  Arena() = default;

  Status Reserve(size_t bytes) {
    try {
      buf_.assign(bytes, 0);
      return Status::Ok();
    } catch (...) {
      return Status(StatusCode::kOutOfMemory, "Arena reserve failed");
    }
  }

  uint8_t* base() { return buf_.data(); }
  const uint8_t* base() const { return buf_.data(); }
  size_t capacity() const { return buf_.size(); }

 private:
  std::vector<uint8_t> buf_;
};

}  // namespace aln

