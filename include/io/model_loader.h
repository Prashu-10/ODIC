#pragma once
#include <string>

#include "core/status.h"
#include "runtime/graph.h"

namespace aln {

// Keep JSON schema minimal at first. Later you can swap to flatbuffers.
struct ModelLoadOptions {
  bool allow_missing_weights = false;
};

Status LoadModelJson(const std::string& json_path, Graph* g, const ModelLoadOptions& opt);

}  // namespace aln

