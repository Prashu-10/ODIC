#pragma once

#include <string>

namespace aln::app {

struct RunArgs {
  std::string model_json = "assets/models/alexnet/alexnet.json";
  std::string weights_bin = "assets/models/alexnet/weights.bin";
  std::string scales_bin  = "assets/models/alexnet/scales.bin";
  std::string input_rgb_u8 = "assets/testdata/cat_224x224_rgb.bin";
  std::string labels_txt   = "assets/models/alexnet/labels.txt";

  bool use_mmap = true;
  bool nchw = true;

  // Input quant (must match model's first tensor quant if you want correctness)
  float input_scale = 0.02f;
  int input_zero = 0;

  int topk = 5;
};

RunArgs ParseRunArgs(int argc, char** argv);

}  // namespace aln::app

