#pragma once
#include <string>
#include <utility>

namespace aln {

enum class StatusCode : int {
  kOk = 0,
  kInvalidArgument,
  kNotFound,
  kIOError,
  kOutOfMemory,
  kUnimplemented,
  kInternal,
};

class Status {
 public:
  Status() : code_(StatusCode::kOk) {}
  static Status Ok() { return Status(); }

  Status(StatusCode code, std::string msg) : code_(code), msg_(std::move(msg)) {}

  bool ok() const { return code_ == StatusCode::kOk; }
  StatusCode code() const { return code_; }
  const std::string& message() const { return msg_; }

  std::string ToString() const;

 private:
  StatusCode code_;
  std::string msg_;
};

template <class T>
class Result {
 public:
  Result(Status s) : st_(std::move(s)), has_(false) {}
  Result(T v) : st_(Status::Ok()), val_(std::move(v)), has_(true) {}

  bool ok() const { return st_.ok(); }
  const Status& status() const { return st_; }

  const T& value() const { return val_; }
  T& value() { return val_; }

 private:
  Status st_;
  T val_{};
  bool has_{false};
};

}  // namespace aln

