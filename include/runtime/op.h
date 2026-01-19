#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"

namespace aln {

class Graph;
struct RunContext;

class Op {
 public:
  virtual ~Op() = default;

  virtual const char* Type() const = 0;

  // Fill output tensor shapes/dtypes, validate args.
  virtual Status Infer(Graph& g) = 0;

  // Execute using tensors in Graph + ctx (arena pointers, scratch).
  virtual Status Run(Graph& g, RunContext& ctx) = 0;

  // If true, op may write output into input buffer (alias) when executor allows.
  virtual bool SupportsInplace() const { return false; }

  // Index of preferred inplace input (default 0).
  virtual int InplaceInputIndex() const { return 0; }
};

using OpPtr = std::unique_ptr<Op>;

}  // namespace aln

