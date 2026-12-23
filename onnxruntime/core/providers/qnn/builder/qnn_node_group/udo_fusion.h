// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <map>
#include <memory>
#include <unordered_map>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class QnnModelWrapper;
/// <summary>
/// Represents a UDO using an existing QDQ group or a standalone target with optional DQ/Q fusion.
/// </summary>
class UDOQDQFusion : public IQnnNodeGroup {
 public:
  enum class Mode {
    Grouped,  // Use ORT's existing QDQ group as-is, without splitting it on rejection.
    Fused,    // Try folding nearby DQ/Q into a standalone target.
    Unfused,  // Use the standalone target's original I/O and leave DQ/Q in place.
  };

  struct IoSlot {
    const OrtNodeUnitIODef* definition;  // nullptr only for an absent ONNX slot.
    std::string name;
  };

  UDOQDQFusion(
      const std::string& op_type,
      const std::string& op_package,
      const std::map<size_t, const OrtNodeUnit*>& input_dq_units,
      const OrtNodeUnit& node_unit,
      const std::map<size_t, const OrtNodeUnit*>& output_q_units,
      std::vector<IoSlot> input_slots,
      std::vector<IoSlot> output_slots);
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(UDOQDQFusion);

  Ort::Status IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const override;
  Ort::Status AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const override;
  gsl::span<const OrtNodeUnit* const> GetNodeUnits() const override;
  const OrtNodeUnit* GetTargetNodeUnit() const override;
  std::string_view Type() const override { return "UDOQDQFusion"; }

  /// <summary>
  /// Validates grouped I/O for an existing QDQ group, or original/fused I/O for a standalone target.
  /// </summary>
  /// <param name="qnn_model_wrapper">Used for validation and traverse/query the graph</param>
  /// <param name="udo_node_unit">UDO target node unit</param>
  /// <param name="node_to_node_unit">Maps a Node to a OrtNodeUnit.</param>
  /// <param name="node_unit_to_qnn_node_group">Maps a OrtNodeUnit to a IQnnNodeGroup.</param>
  /// <param name="logger"></param>
  /// <param name="mode">Grouped I/O, surrounding DQ/Q fusion, or original standalone I/O</param>
  /// <returns>A valid IQnnNodeGroup on success or an empty std::unique_ptr otherwise</returns>
  static std::unique_ptr<IQnnNodeGroup> TryFusion(
      const std::string& op_type,
      const std::string& op_package,
      QnnModelWrapper& qnn_model_wrapper,
      const OrtNodeUnit& udo_node_unit,
      const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
      const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
      const Ort::Logger& logger,
      Mode mode);

 private:
  const std::string op_type_;
  const std::string op_package_;
  const OrtNodeUnit* node_unit_;
  const std::vector<IoSlot> input_slots_;
  const std::vector<IoSlot> output_slots_;
  std::vector<const OrtNodeUnit*> all_nodes_;
};

}  // namespace qnn
}  // namespace onnxruntime
