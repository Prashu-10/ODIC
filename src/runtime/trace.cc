#include "runtime/trace.h"

#include <sstream>

#include "core/dtype.h"
#include "core/utils.h"

namespace aln {

std::string Trace::DumpPlan(const Graph& g, const PlanResult& plan, const TraceDumpOptions& opt) {
  std::ostringstream oss;
  oss << "=== Memory Plan ===\n";
  oss << "peak_arena_bytes=" << plan.peak_arena_bytes << " alignment=" << plan.alignment << "\n";

  oss << "tid\tname\tdtype\tbytes";
  if (opt.show_shapes) oss << "\tshape";
  if (opt.show_life) oss << "\tbirth\tdeath";
  if (opt.show_offsets) oss << "\toffset";
  oss << "\n";

  for (size_t tid = 0; tid < g.num_tensors(); ++tid) {
    const Tensor& t = g.tensor((int)tid);
    oss << tid << "\t" << t.name << "\t" << DTypeName(t.dtype) << "\t" << t.bytes;
    if (opt.show_shapes) {
      oss << "\t[";
      for (size_t i = 0; i < t.shape.size(); ++i) {
        oss << t.shape[i];
        if (i + 1 < t.shape.size()) oss << ",";
      }
      oss << "]";
    }
    if (opt.show_life) {
      const auto& lr = plan.life[tid];
      oss << "\t" << lr.birth << "\t" << lr.death;
    }
    if (opt.show_offsets) {
      oss << "\t" << (t.is_weight ? 0 : t.arena_offset);
    }
    oss << "\n";
  }

  return oss.str();
}

}  // namespace aln

