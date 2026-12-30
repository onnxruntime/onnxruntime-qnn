// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_node_group/sequence_utils.h"

#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_op_types.h"

namespace onnxruntime {
namespace qnn {

bool GetUniformElementShape(const QnnModelWrapper& qmw,
                            const SequenceState& sequence,
                            bool allow_scalar,
                            std::vector<uint32_t>& elem_shape) {
  const size_t n = sequence.Length();
  if (n == 0) return false;

  // Compare raw ranks first: GetOnnxShape maps {} to {1}, which would hide a scalar/[1] mix.
  const auto& raw_0 = sequence.Element(0).shape;
  if (!raw_0.has_value() || (!allow_scalar && raw_0->empty())) return false;

  std::vector<uint32_t> first_shape;
  if (!qmw.GetOnnxShape(raw_0, first_shape)) return false;

  uint64_t num_elems = 1;
  for (uint32_t d : first_shape) {
    if (d == 0) return false;
    num_elems *= d;
    if (num_elems > std::numeric_limits<uint32_t>::max()) return false;
  }

  for (size_t i = 1; i < n; ++i) {
    const auto& raw_i = sequence.Element(i).shape;
    if (!raw_i.has_value() || raw_i->size() != raw_0->size()) return false;

    std::vector<uint32_t> shape_i;
    if (!qmw.GetOnnxShape(raw_i, shape_i) || shape_i != first_shape) return false;
  }

  elem_shape = std::move(first_shape);
  return true;
}

const OrtNodeUnit* FindUniqueSequenceConsumer(
    const std::string& seq_output_name,
    const std::string& required_op_type,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit) {
  // Count all raw-node consumers so QDQ-wrapped fan-out cannot look unique.
  const OrtNodeUnit* result = nullptr;
  size_t total_consumers = 0;
  for (const auto& [node_ptr, unit_ptr] : node_to_node_unit) {
    if (unit_ptr == nullptr) continue;
    const Ort::ConstNode candidate_node(node_ptr);
    bool consumes_sequence = false;
    for (const auto& inp : candidate_node.GetInputs()) {
      if (inp.GetName() == seq_output_name) {
        consumes_sequence = true;
        break;
      }
    }
    if (!consumes_sequence) continue;
    ++total_consumers;
    // Track the expected consumer only if it is a SingleNode with the right op type.
    if (unit_ptr->UnitType() == OrtNodeUnit::Type::SingleNode &&
        unit_ptr->OpType() == required_op_type) {
      result = unit_ptr;
    }
  }
  // Require one matching SingleNode consumer across the whole graph.
  return (total_consumers == 1 && result != nullptr) ? result : nullptr;
}

std::optional<SequenceFusionCandidate> TryResolveSequenceConstruct(
    QnnModelWrapper& qmw,
    const OrtNodeUnit& construct_unit,
    const std::string& terminal_op_type,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group) {
  if (construct_unit.OpType() != kOpSequenceConstruct ||
      construct_unit.UnitType() != OrtNodeUnit::Type::SingleNode) {
    return std::nullopt;
  }

  const auto outputs = Ort::ConstNode(&construct_unit.GetNode()).GetOutputs();
  if (outputs.size() != 1) {
    return std::nullopt;
  }
  const std::string sequence_name = outputs[0].GetName();
  if (qmw.IsGraphOutput(sequence_name)) {
    return std::nullopt;
  }

  const OrtNodeUnit* terminal_unit = FindUniqueSequenceConsumer(sequence_name, terminal_op_type, node_to_node_unit);
  if (terminal_unit == nullptr || node_unit_to_qnn_node_group.count(&construct_unit) != 0 ||
      node_unit_to_qnn_node_group.count(terminal_unit) != 0) {
    return std::nullopt;
  }

  SequenceFusionCandidate candidate;
  candidate.sequence.sources = construct_unit.Inputs();
  candidate.sequence.logical_order.resize(candidate.sequence.sources.size());
  std::iota(candidate.sequence.logical_order.begin(), candidate.sequence.logical_order.end(), SequenceState::SourceId{0});
  candidate.sequence.prefix_units.push_back(&construct_unit);
  candidate.terminal_unit = terminal_unit;
  return candidate;
}

Ort::Status GetNormalizedPosition(QnnModelWrapper& qmw,
                                  const OrtNodeUnitIODef& pos_input,
                                  size_t sequence_length,
                                  int32_t& normalized_position) {
  RETURN_IF_NOT(sequence_length > 0 && sequence_length <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                "SequenceAtFusion: sequence length is outside the supported int32 range.");
  RETURN_IF_NOT(pos_input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
                    pos_input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                "SequenceAtFusion: position must have int32 or int64 type.");

  TensorInfo pos_info{};
  RETURN_IF_ERROR(qmw.GetTensorInfo(pos_input, pos_info));
  RETURN_IF_NOT(pos_info.is_initializer, "SequenceAtFusion: position must be a constant initializer.");

  std::vector<uint8_t> raw_bytes;
  RETURN_IF_ERROR(qmw.UnpackInitializerData(pos_info.initializer_tensor, raw_bytes));
  int64_t position = 0;
  if (pos_input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    RETURN_IF_NOT(raw_bytes.size() == sizeof(int64_t), "SequenceAtFusion: invalid int64 position initializer.");
    std::memcpy(&position, raw_bytes.data(), sizeof(int64_t));
  } else {
    RETURN_IF_NOT(raw_bytes.size() == sizeof(int32_t), "SequenceAtFusion: invalid int32 position initializer.");
    int32_t position32 = 0;
    std::memcpy(&position32, raw_bytes.data(), sizeof(int32_t));
    position = position32;
  }

  // Check the original value before normalization or narrowing.
  const int64_t length = static_cast<int64_t>(sequence_length);
  RETURN_IF_NOT(position >= -length && position < length, "SequenceAtFusion: static position is out of range.");
  if (position < 0) {
    position += length;
  }
  normalized_position = static_cast<int32_t>(position);
  return Ort::Status();
}

Ort::Status RegisterSequenceInputs(QnnModelWrapper& qmw,
                                   const SequenceState& sequence,
                                   const char* error_message) {
  for (size_t i = 0; i < sequence.Length(); ++i) {
    const auto& input = sequence.Element(i);
    if (!qmw.IsQnnTensorWrapperExist(input.name)) {
      QnnTensorWrapper tensor;
      RETURN_IF_ERROR(qmw.MakeTensorWrapper(input, tensor));
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(tensor)), error_message);
    }
  }
  return Ort::Status();
}

Qnn_TensorType_t GetSequenceOutputTensorType(const QnnModelWrapper& qmw, const std::string& output_name) {
  return qmw.IsGraphOutput(output_name) ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
}

}  // namespace qnn
}  // namespace onnxruntime
