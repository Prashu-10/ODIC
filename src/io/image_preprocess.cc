#include "io/image_preprocess.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/utils.h"

namespace aln {

static inline int8_t clamp_i8(int32_t v) {
  if (v < -128) return -128;
  if (v > 127) return 127;
  return static_cast<int8_t>(v);
}

Status PreprocessRGBU8ToI8(
    const uint8_t* rgb_u8, size_t nbytes,
    std::vector<int8_t>* out_i8,
    const PreprocessOptions& opt) {
  if (!rgb_u8) return Status(StatusCode::kInvalidArgument, "Preprocess: rgb_u8 is null");
  if (!out_i8) return Status(StatusCode::kInvalidArgument, "Preprocess: out_i8 is null");
  if (opt.H <= 0 || opt.W <= 0) return Status(StatusCode::kInvalidArgument, "Preprocess: invalid H/W");

  const size_t expected = static_cast<size_t>(opt.H) * static_cast<size_t>(opt.W) * 3u;
  if (nbytes < expected) {
    return Status(StatusCode::kInvalidArgument, "Preprocess: input bytes < H*W*3");
  }

  const float out_scale = opt.out_q.scale;
  const int32_t out_zero = opt.out_q.zero;
  if (!(out_scale > 0.0f)) return Status(StatusCode::kInvalidArgument, "Preprocess: out scale must be > 0");

  const size_t out_numel = static_cast<size_t>(opt.H) * static_cast<size_t>(opt.W) * 3u;
  out_i8->resize(out_numel);

  // layout:
  // - if nchw: [C,H,W] flattened
  // - else nhwc: [H,W,C] flattened
  for (int h = 0; h < opt.H; ++h) {
    for (int w = 0; w < opt.W; ++w) {
      const size_t in_base = (static_cast<size_t>(h) * opt.W + w) * 3u;

      for (int c = 0; c < 3; ++c) {
        const float x = static_cast<float>(rgb_u8[in_base + static_cast<size_t>(c)]);
        const float norm = (x - opt.mean[c]) / opt.std[c];

        // quantize: q = round(norm / out_scale) + out_zero
        float qf = norm / out_scale + static_cast<float>(out_zero);
        int32_t qi = static_cast<int32_t>(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));

        const int8_t q8 = clamp_i8(qi);

        if (opt.nchw) {
          const size_t out_idx = (static_cast<size_t>(c) * opt.H + h) * opt.W + w;
          (*out_i8)[out_idx] = q8;
        } else {
          const size_t out_idx = (static_cast<size_t>(h) * opt.W + w) * 3u + static_cast<size_t>(c);
          (*out_i8)[out_idx] = q8;
        }
      }
    }
  }

  return Status::Ok();
}

}  // namespace aln

