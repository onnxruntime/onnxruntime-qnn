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
/// Represents a UDO node, routed to a QNN op package through op_packages, together with the adjacent DQ inputs and
/// Q outputs it absorbs (possibly none). This is translated into a QNN custom op. One day this should be implemented
/// in the QDQ actions. The contained OrtNodeUnits are of type SingleNode since they are not a part of a QDQ node unit.
///
/// I/O contract with the package: tensors are passed in ONNX order. An absent optional input or output is passed as a
/// QNN NULL tensor at its ONNX position. The tensor count follows the ONNX node, so trailing optional I/O may be
/// either omitted or NULL; packages must treat both as absent.
/// </summary>
class UDOQDQFusion : public IQnnNodeGroup {
 public:
  UDOQDQFusion(
      const std::string& op_type,
      const std::string& op_package,
      const std::map<size_t, const OrtNodeUnit*>& input_dq_units,
      const OrtNodeUnit& node_unit,
      const std::map<size_t, const OrtNodeUnit*>& output_q_units);
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(UDOQDQFusion);

  Ort::Status IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const override;
  Ort::Status AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const override;
  gsl::span<const OrtNodeUnit* const> GetNodeUnits() const override;
  const OrtNodeUnit* GetTargetNodeUnit() const override;
  std::string_view Type() const override { return "UDOQDQFusion"; }

  /// <summary>
  /// Builds a candidate for the given UDO node and validates it against the op package. Adjacent standalone DQ
  /// inputs and Q outputs are absorbed, so the package sees their quantized tensors instead of the float ones. No
  /// candidate is built if an adjacent node is part of a QDQ node unit.
  /// </summary>
  /// <param name="op_type">QNN op type of the custom op; the ONNX op type of the node.</param>
  /// <param name="op_package">QNN package name to validate against.</param>
  /// <param name="qnn_model_wrapper">Used for validation and traverse/query the graph</param>
  /// <param name="input_dq_unit">The UDO node unit</param>
  /// <param name="node_to_node_unit">Maps a Node to a OrtNodeUnit.</param>
  /// <param name="node_unit_to_qnn_node_group">Maps a OrtNodeUnit to a IQnnNodeGroup.</param>
  /// <param name="logger"></param>
  /// <returns>A valid IQnnNodeGroup on success or an empty std::unique_ptr otherwise</returns>
  static std::unique_ptr<IQnnNodeGroup> TryFusion(
      const std::string& op_type,
      const std::string& op_package,
      QnnModelWrapper& qnn_model_wrapper,
      const OrtNodeUnit& input_dq_unit,
      const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
      const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
      const Ort::Logger& logger);

 private:
  const std::string op_type_;
  const std::string op_package_;
  const std::map<size_t, const OrtNodeUnit*> input_node_units_;
  const OrtNodeUnit* node_unit_;
  const std::map<size_t, const OrtNodeUnit*> output_node_units_;
  std::vector<const OrtNodeUnit*> all_nodes_;
};

}  // namespace qnn
}  // namespace onnxruntime
