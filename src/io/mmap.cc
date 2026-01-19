#include "io/mmap.h"

#include <cstring>

#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aln {

MMapFile::~MMapFile() { Close(); }

Status MMapFile::OpenReadOnly(const std::string& path) {
  Close();

#if defined(__APPLE__) || defined(__linux__)
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status(StatusCode::kIOError, "mmap open failed: " + path + " err=" + std::string(std::strerror(errno)));
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return Status(StatusCode::kIOError, "mmap fstat failed: " + path);
  }

  size_ = static_cast<size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    handle_ = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
    data_ = nullptr;
    return Status::Ok();
  }

  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) {
    ::close(fd);
    return Status(StatusCode::kIOError, "mmap failed: " + path + " err=" + std::string(std::strerror(errno)));
  }

  handle_ = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
  data_ = reinterpret_cast<const uint8_t*>(p);
  return Status::Ok();
#else
  (void)path;
  return Status(StatusCode::kUnimplemented, "MMapFile not implemented on this platform");
#endif
}

void MMapFile::Close() {
#if defined(__APPLE__) || defined(__linux__)
  if (data_ && size_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
  }
  data_ = nullptr;
  size_ = 0;

  if (handle_) {
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(handle_));
    ::close(fd);
  }
  handle_ = nullptr;
#else
  data_ = nullptr;
  size_ = 0;
  handle_ = nullptr;
#endif
}

}  // namespace aln

