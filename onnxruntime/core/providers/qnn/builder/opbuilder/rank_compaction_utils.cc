// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/opbuilder/rank_compaction_utils.h"

#include <string>
#include <unordered_set>
#include <utility>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"

namespace onnxruntime {
namespace qnn {
namespace {

bool IsEligiblePointwiseUnary(const OrtNodeUnit& node_unit,
                              const TensorInfo& input, const TensorInfo& output) {
  return node_unit.UnitType() == OrtNodeUnit::Type::SingleNode && node_unit.Domain() == kOnnxDomain &&
         GetRankCompactionPolicy(node_unit.OpType()) == RankCompactionPolicy::PointwiseUnary &&
         node_unit.Inputs().size() == 1 && node_unit.Outputs().size() == 1 &&
         input.shape.size() == 6 && input.shape == output.shape &&
         input.qnn_data_type == output.qnn_data_type &&
         (input.qnn_data_type == QNN_DATATYPE_FLOAT_16 || input.qnn_data_type == QNN_DATATYPE_FLOAT_32) &&
         !input.quant_param.IsQuantized() && !output.quant_param.IsQuantized() &&
         utils::GetPointwiseUnaryPhysicalShape(input.shape).has_value();
}

RankCompactionGraphPlan BuildRankCompactionGraphPlan(const QnnModelWrapper& wrapper) {
  if (wrapper.GetQnnBackendType() != QnnBackendType::HTP) {
    return {};
  }
  const Ort::ConstGraph graph(&wrapper.GetOrtGraph());
  const auto nodes = graph.GetNodes();
  if (nodes.empty()) {
    return {};
  }

  RankCompactionGraphPlan result;
  result.eligible_nodes.reserve(nodes.size());
  std::unordered_set<std::string> produced_outputs;
  produced_outputs.reserve(nodes.size());

  const auto add_tensor = [&](const std::string& name, const TensorInfo& info) {
    const auto physical_shape = utils::GetPointwiseUnaryPhysicalShape(info.shape);
    if (!physical_shape) {
      return false;
    }
    const auto [it, inserted] = result.tensor_shapes.emplace(
        name, RankCompactionTensorShape{info.shape, *physical_shape, info.qnn_data_type});
    return inserted || (it->second.logical_shape == info.shape &&
                        it->second.physical_shape == *physical_shape &&
                        it->second.qnn_data_type == info.qnn_data_type);
  };

  for (const auto& node : nodes) {
    if (static_cast<const OrtNode*>(node) == nullptr || node.GetDomain() != kOnnxDomain ||
        GetRankCompactionPolicy(node.GetOperatorType()) != RankCompactionPolicy::PointwiseUnary) {
      return {};
    }
    const OrtNodeUnit member(static_cast<const OrtNode*>(node), wrapper.GetOrtApi());
    if (member.Inputs().size() != 1 || member.Outputs().size() != 1) {
      return {};
    }
    TensorInfo input = {};
    TensorInfo output = {};
    if (!wrapper.GetTensorInfo(member.Inputs()[0], input).IsOK() ||
        !wrapper.GetTensorInfo(member.Outputs()[0], output).IsOK() ||
        !IsEligiblePointwiseUnary(member, input, output) ||
        !add_tensor(member.Inputs()[0].name, input) || !add_tensor(member.Outputs()[0].name, output)) {
      return {};
    }
    result.eligible_nodes.insert(static_cast<const OrtNode*>(node));
    produced_outputs.insert(member.Outputs()[0].name);
  }

  // A passthrough input or initializer must retain its logical descriptor.
  // Every exposed output must be produced by an eligible pointwise node.
  for (const auto& output : graph.GetOutputs()) {
    if (produced_outputs.count(output.GetName()) == 0) {
      return {};
    }
  }
  return result;
}

}  // namespace

const RankCompactionGraphPlan& QnnModelWrapper::GetRankCompactionGraphPlan() const {
  if (!rank_compaction_plan_) {
    rank_compaction_plan_.emplace(BuildRankCompactionGraphPlan(*this));
  }
  return *rank_compaction_plan_;
}

bool QnnModelWrapper::IsRankCompactionEnabled(const OrtNodeUnit& node_unit) const {
  if (GetQnnBackendType() != QnnBackendType::HTP ||
      GetRankCompactionPolicy(node_unit.OpType()) != RankCompactionPolicy::PointwiseUnary ||
      node_unit.UnitType() != OrtNodeUnit::Type::SingleNode || node_unit.Domain() != kOnnxDomain ||
      node_unit.Inputs().size() != 1 || node_unit.Outputs().size() != 1) {
    return false;
  }
  TensorInfo input = {};
  TensorInfo output = {};
  if (!GetTensorInfo(node_unit.Inputs()[0], input).IsOK() ||
      !GetTensorInfo(node_unit.Outputs()[0], output).IsOK() ||
      !IsEligiblePointwiseUnary(node_unit, input, output)) {
    return false;
  }
  return GetRankCompactionGraphPlan().eligible_nodes.count(&node_unit.GetNode()) != 0;
}

Ort::Status QnnModelWrapper::GetPhysicalTensorShape(const std::string& tensor_name,
                                                    const TensorInfo& tensor_info,
                                                    std::vector<uint32_t>& shape) const {
  shape = tensor_info.shape;
  if (GetQnnBackendType() != QnnBackendType::HTP) {
    return Ort::Status();
  }
  const auto* graph_plan = GetCachedRankCompactionGraphPlan();
  if (graph_plan == nullptr) {
    return Ort::Status();
  }
  const auto it = graph_plan->tensor_shapes.find(tensor_name);
  if (it == graph_plan->tensor_shapes.end()) {
    return Ort::Status();
  }
  const auto& planned = it->second;
  RETURN_IF_NOT(tensor_info.shape == planned.logical_shape &&
                    tensor_info.qnn_data_type == planned.qnn_data_type &&
                    !tensor_info.quant_param.IsQuantized(),
                "Logical tensor metadata does not match the rank-compaction plan.");
  shape = planned.physical_shape;
  return Ort::Status();
}

bool QnnModelWrapper::IsTensorCompatibleWithRankCompaction(const QnnTensorWrapper& tensor) const {
  const auto* plan = GetCachedRankCompactionGraphPlan();
  if (plan == nullptr) {
    return true;
  }
  const auto it = plan->tensor_shapes.find(tensor.GetName());
  if (it == plan->tensor_shapes.end()) {
    return true;
  }
  return tensor.GetTensorDims() == it->second.physical_shape &&
         tensor.GetTensorDataType() == it->second.qnn_data_type &&
         tensor.GetTensorType() == GetTensorType(tensor.GetName()) &&
         !tensor.GetQnnQuantParams().IsQuantized();
}

}  // namespace qnn
}  // namespace onnxruntime
