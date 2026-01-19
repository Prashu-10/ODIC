#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/status.h"

namespace aln {

Status ReadFileToBytes(const std::string& path, std::vector<uint8_t>* out);
Status WriteBytesToFile(const std::string& path, const uint8_t* data, size_t n);

}  // namespace aln

