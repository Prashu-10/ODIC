#include "io/weights_loader.h"

#include <cstdint>
#include <cstring>

#include "core/logging.h"
#include "io/tensor_io.h"

namespace aln {

static inline bool InBounds(size_t off, size_t bytes, size_t cap) {
  return off <= cap && bytes <= cap - off;
}

template <typename T>
static inline bool ReadPod(const uint8_t* base, size_t cap, size_t* cursor, T* out) {
  if (!out) return false;
  if (*cursor + sizeof(T) > cap) return false;
  std::memcpy(out, base + *cursor, sizeof(T));
  *cursor += sizeof(T);
  return true;
}

static inline bool ReadBytes(const uint8_t* base, size_t cap, size_t* cursor, uint8_t* dst, size_t n) {
  if (*cursor + n > cap) return false;
  std::memcpy(dst, base + *cursor, n);
  *cursor += n;
  return true;
}

static Result<std::unordered_map<std::string, WeightBlob>> ParseWeightsIndex(
    const uint8_t* base, size_t cap) {
  if (!base || cap < 12) return Status(StatusCode::kIOError, "weights file too small");

  size_t cur = 0;
  uint32_t magic = 0, ver = 0, nblobs = 0;
  if (!ReadPod(base, cap, &cur, &magic) ||
      !ReadPod(base, cap, &cur, &ver) ||
      !ReadPod(base, cap, &cur, &nblobs)) {
    return Status(StatusCode::kIOError, "weights header read failed");
  }
  if (magic != 0x414C4E57u) return Status(StatusCode::kIOError, "weights magic mismatch (expected ALNW)");
  if (ver != 1u) return Status(StatusCode::kIOError, "weights version unsupported");

  std::unordered_map<std::string, WeightBlob> out;

  for (uint32_t i = 0; i < nblobs; ++i) {
    uint32_t name_len = 0;
    if (!ReadPod(base, cap, &cur, &name_len)) return Status(StatusCode::kIOError, "weights name_len read failed");
    if (name_len == 0 || name_len > 4096) return Status(StatusCode::kIOError, "weights invalid name_len");

    std::string name;
    name.resize(name_len);
    if (!ReadBytes(base, cap, &cur, reinterpret_cast<uint8_t*>(&name[0]), name_len)) {
      return Status(StatusCode::kIOError, "weights name read failed");
    }

    uint64_t w_off = 0, w_bytes = 0, b_off = 0, b_bytes = 0;
    if (!ReadPod(base, cap, &cur, &w_off) ||
        !ReadPod(base, cap, &cur, &w_bytes) ||
        !ReadPod(base, cap, &cur, &b_off) ||
        !ReadPod(base, cap, &cur, &b_bytes)) {
      return Status(StatusCode::kIOError, "weights blob fields read failed");
    }

    if (!InBounds((size_t)w_off, (size_t)w_bytes, cap)) return Status(StatusCode::kIOError, "weights w out of bounds");
    if (!InBounds((size_t)b_off, (size_t)b_bytes, cap)) return Status(StatusCode::kIOError, "weights b out of bounds");

    WeightBlob wb;
    wb.w_i8 = reinterpret_cast<const int8_t*>(base + (size_t)w_off);
    wb.b_i32 = reinterpret_cast<const int32_t*>(base + (size_t)b_off);
    wb.w_bytes = (size_t)w_bytes;
    wb.b_bytes = (size_t)b_bytes;

    out.emplace(std::move(name), std::move(wb));
  }

  return out;
}

static Status ApplyScalesIndex(const uint8_t* base, size_t cap,
                               std::unordered_map<std::string, WeightBlob>* blobs) {
  if (!base || cap < 12) return Status(StatusCode::kIOError, "scales file too small");
  if (!blobs) return Status(StatusCode::kInvalidArgument, "blobs is null");

  size_t cur = 0;
  uint32_t magic = 0, ver = 0, nblobs = 0;
  if (!ReadPod(base, cap, &cur, &magic) ||
      !ReadPod(base, cap, &cur, &ver) ||
      !ReadPod(base, cap, &cur, &nblobs)) {
    return Status(StatusCode::kIOError, "scales header read failed");
  }
  if (magic != 0x414C4E53u) return Status(StatusCode::kIOError, "scales magic mismatch (expected ALNS)");
  if (ver != 1u) return Status(StatusCode::kIOError, "scales version unsupported");

  for (uint32_t i = 0; i < nblobs; ++i) {
    uint32_t name_len = 0;
    if (!ReadPod(base, cap, &cur, &name_len)) return Status(StatusCode::kIOError, "scales name_len read failed");
    if (name_len == 0 || name_len > 4096) return Status(StatusCode::kIOError, "scales invalid name_len");

    std::string name;
    name.resize(name_len);
    if (!ReadBytes(base, cap, &cur, reinterpret_cast<uint8_t*>(&name[0]), name_len)) {
      return Status(StatusCode::kIOError, "scales name read failed");
    }

    uint32_t oc = 0;
    uint64_t sc_off = 0, z_off = 0;
    if (!ReadPod(base, cap, &cur, &oc) ||
        !ReadPod(base, cap, &cur, &sc_off) ||
        !ReadPod(base, cap, &cur, &z_off)) {
      return Status(StatusCode::kIOError, "scales fields read failed");
    }

    const size_t sc_bytes = (size_t)oc * sizeof(float);
    const size_t z_bytes  = (size_t)oc * sizeof(int32_t);
    if (!InBounds((size_t)sc_off, sc_bytes, cap)) return Status(StatusCode::kIOError, "scales out of bounds");
    if (!InBounds((size_t)z_off,  z_bytes,  cap)) return Status(StatusCode::kIOError, "zeros out of bounds");

    auto it = blobs->find(name);
    if (it == blobs->end()) continue;  // allow extra entries

    const float* sc = reinterpret_cast<const float*>(base + (size_t)sc_off);
    const int32_t* zz = reinterpret_cast<const int32_t*>(base + (size_t)z_off);

    it->second.w_q.scales.assign(sc, sc + oc);
    it->second.w_q.zeros.assign(zz, zz + oc);
  }

  return Status::Ok();
}

Status WeightStore::LoadFromFiles(const std::string& weights_bin, const std::string& scales_bin) {
  Clear();

  Status s1 = ReadFileToBytes(weights_bin, &weights_ram_);
  if (!s1.ok()) return s1;
  Status s2 = ReadFileToBytes(scales_bin, &scales_ram_);
  if (!s2.ok()) return s2;

  auto r = ParseWeightsIndex(weights_ram_.data(), weights_ram_.size());
  if (!r.ok()) return r.status();
  blobs_ = std::move(r.value());

  Status s3 = ApplyScalesIndex(scales_ram_.data(), scales_ram_.size(), &blobs_);
  if (!s3.ok()) return s3;

  ALN_LOGI("WeightStore loaded (RAM): blobs=%zu", blobs_.size());
  return Status::Ok();
}

Status WeightStore::MMapFromFiles(const std::string& weights_bin, const std::string& scales_bin) {
  Clear();

  Status s1 = weights_map_.OpenReadOnly(weights_bin);
  if (!s1.ok()) return s1;
  Status s2 = scales_map_.OpenReadOnly(scales_bin);
  if (!s2.ok()) return s2;

  auto r = ParseWeightsIndex(weights_map_.data(), weights_map_.size());
  if (!r.ok()) return r.status();
  blobs_ = std::move(r.value());

  Status s3 = ApplyScalesIndex(scales_map_.data(), scales_map_.size(), &blobs_);
  if (!s3.ok()) return s3;

  ALN_LOGI("WeightStore loaded (MMAP): blobs=%zu", blobs_.size());
  return Status::Ok();
}

void WeightStore::Clear() {
  weights_map_.Close();
  scales_map_.Close();
  weights_ram_.clear();
  scales_ram_.clear();
  blobs_.clear();
}

const WeightBlob* WeightStore::Get(const std::string& key) const {
  auto it = blobs_.find(key);
  if (it == blobs_.end()) return nullptr;
  return &it->second;
}

}  // namespace aln

