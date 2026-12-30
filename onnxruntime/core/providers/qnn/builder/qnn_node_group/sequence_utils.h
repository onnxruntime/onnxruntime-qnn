// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "QnnTypes.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class IQnnNodeGroup;
class QnnModelWrapper;

// Source IDs are stable pool indices; logical order retains the original raw tensor metadata.
struct SequenceState {
  using SourceId = size_t;

  std::vector<OrtNodeUnitIODef> sources;
  std::vector<SourceId> logical_order;
  std::vector<const OrtNodeUnit*> prefix_units;

  size_t Length() const { return logical_order.size(); }
  const OrtNodeUnitIODef& Element(size_t index) const { return sources[logical_order[index]]; }
  const OrtNodeUnit& ConstructUnit() const { return *prefix_units.front(); }
};

// All metadata and graph pointers belong to the current capability/composition pass.
struct SequenceFusionCandidate {
  SequenceState sequence;
  const OrtNodeUnit* terminal_unit = nullptr;
};

// Counts every raw-node consumer before requiring one SingleNode of the requested type.
const OrtNodeUnit* FindUniqueSequenceConsumer(
    const std::string& seq_output_name,
    const std::string& required_op_type,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit);

// Resolves only SequenceConstruct with identity element order; creates no QNN registrations.
std::optional<SequenceFusionCandidate> TryResolveSequenceConstruct(
    QnnModelWrapper& qmw,
    const OrtNodeUnit& construct_unit,
    const std::string& terminal_op_type,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group);

// Requires identical static raw shapes (rank-0 and [1] differ), positive dims, and a UINT32 element count.
// On success, elem_shape holds the QNN-normalized shape of element 0.
bool GetUniformElementShape(const QnnModelWrapper& qmw,
                            const SequenceState& sequence,
                            bool allow_scalar,
                            std::vector<uint32_t>& elem_shape);

// The matcher checks raw scalar shape; this helper checks the constant value before narrowing.
Ort::Status GetNormalizedPosition(QnnModelWrapper& qmw,
                                  const OrtNodeUnitIODef& pos_input,
                                  size_t sequence_length,
                                  int32_t& normalized_position);

// Registers logical elements in order, preserving wrappers from upstream producers.
Ort::Status RegisterSequenceInputs(QnnModelWrapper& qmw,
                                   const SequenceState& sequence,
                                   const char* error_message);

Qnn_TensorType_t GetSequenceOutputTensorType(const QnnModelWrapper& qmw, const std::string& output_name);

}  // namespace qnn
}  // namespace onnxruntime
