#include "core/status.h"

#include <sstream>

namespace aln {

std::string Status::ToString() const {
  if (ok()) return "OK";
  std::ostringstream oss;
  oss << "Status(";
  switch (code_) {
    case StatusCode::kOk: oss << "Ok"; break;
    case StatusCode::kInvalidArgument: oss << "InvalidArgument"; break;
    case StatusCode::kNotFound: oss << "NotFound"; break;
    case StatusCode::kIOError: oss << "IOError"; break;
    case StatusCode::kOutOfMemory: oss << "OutOfMemory"; break;
    case StatusCode::kUnimplemented: oss << "Unimplemented"; break;
    case StatusCode::kInternal: oss << "Internal"; break;
  }
  oss << "): " << msg_;
  return oss.str();
}

}  // namespace aln

