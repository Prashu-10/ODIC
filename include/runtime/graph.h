#pragma once
#include <memory>
#include <unordered_map>
#include <vector>

#include "core/status.h"
#include "core/tensor.h"
#include "runtime/op.h"

namespace aln {

struct NodeIO {
  std::vector<int> inputs;   // tensor ids
  std::vector<int> outputs;  // tensor ids
};

class Graph {
 public:
  int AddTensor(const Tensor& t) {
    tensors_.push_back(t);
    return static_cast<int>(tensors_.size() - 1);
  }

  Tensor& tensor(int id) { return tensors_.at(static_cast<size_t>(id)); }
  const Tensor& tensor(int id) const { return tensors_.at(static_cast<size_t>(id)); }

  int AddOp(OpPtr op, NodeIO io) {
    ops_.push_back(std::move(op));
    io_.push_back(std::move(io));
    return static_cast<int>(ops_.size() - 1);
  }

  size_t num_tensors() const { return tensors_.size(); }
  size_t num_ops() const { return ops_.size(); }

  Op& op(int idx) { return *ops_.at(static_cast<size_t>(idx)); }
  const Op& op(int idx) const { return *ops_.at(static_cast<size_t>(idx)); }

  const NodeIO& io(int idx) const { return io_.at(static_cast<size_t>(idx)); }
  NodeIO& io(int idx) { return io_.at(static_cast<size_t>(idx)); }

  // Default: 0..num_ops-1. You can set a custom schedule.
  void SetExecOrder(std::vector<int> order) { exec_order_ = std::move(order); }
  const std::vector<int>& exec_order() const { return exec_order_; }

  Status InferAll() {
    if (exec_order_.empty()) {
      exec_order_.resize(num_ops());
      for (size_t i = 0; i < num_ops(); ++i) exec_order_[i] = static_cast<int>(i);
    }
    for (int oi : exec_order_) {
      auto s = ops_.at(static_cast<size_t>(oi))->Infer(*this);
      if (!s.ok()) return s;
    }
    return Status::Ok();
  }

 private:
  std::vector<Tensor> tensors_;
  std::vector<OpPtr> ops_;
  std::vector<NodeIO> io_;
  std::vector<int> exec_order_;
};

}  // namespace aln

