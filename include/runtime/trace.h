#pragma once
#include <string>

#include "core/status.h"
#include "runtime/graph.h"
#include "runtime/memory_planner.h"

namespace aln {

struct TraceDumpOptions {
  bool show_offsets = true;
  bool show_life = true;
  bool show_shapes = true;
};

class Trace {
 public:
  static std::string DumpPlan(const Graph& g, const PlanResult& plan, const TraceDumpOptions& opt);
};

}  // namespace aln

