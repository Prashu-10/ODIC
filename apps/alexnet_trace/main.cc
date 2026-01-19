#include <iostream>

#include "core/logging.h"
#include "io/model_loader.h"
#include "runtime/memory_planner.h"
#include "runtime/trace.h"

int main(int argc, char** argv) {
  using namespace aln;

  std::string model = "assets/models/alexnet/alexnet.json";
  if (argc > 1) model = argv[1];

  GlobalLogConfig().level = LogLevel::kInfo;

  Graph g;
  Status s = LoadModelJson(model, &g, {});
  if (!s.ok()) {
    std::cerr << "LoadModelJson failed: " << s.ToString() << "\n";
    return 2;
  }

  MemoryPlanner planner;
  PlanResult plan;
  s = planner.Plan(g, &plan);
  if (!s.ok()) {
    std::cerr << "Plan failed: " << s.ToString() << "\n";
    return 3;
  }

  TraceDumpOptions opt;
  opt.show_shapes = true;
  opt.show_life = true;
  opt.show_offsets = true;

  std::cout << Trace::DumpPlan(g, plan, opt) << "\n";
  return 0;
}

