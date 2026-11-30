// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_node_group/reshape_transpose_rank5_to_rank4.h"

#include <gsl/gsl>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_node_group/utils.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/common/inlined_containers.h"
#include "core/providers/qnn/common/qnn_safeint.h"

namespace onnxruntime {
namespace qnn {
namespace {

constexpr size_t kRank5 = 5;
constexpr size_t kRank4 = 4;
constexpr const char* kOpTypeReshape = "Reshape";
constexpr const char* kOpTypeTranspose = "Transpose";
constexpr const char* kAttrTransposePerm = "perm";

using MapNodeToNodeUnit = std::unordered_map<const OrtNode*, const OrtNodeUnit*>;
using MapNodeUnitToGroup = std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>;

std::optional<std::array<const OrtNodeUnit*, 3>> MatchRank5ToRank4Pattern(
    const QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit* reshape1,
    const MapNodeToNodeUnit& node_to_node_unit,
    const MapNodeUnitToGroup& node_unit_to_qnn_node_group,
    [[maybe_unused]] const Ort::Logger& logger) {
  if (reshape1->OpType() != kOpTypeReshape) {
    return std::nullopt;
  }

  const OrtNodeUnit* transpose = GetChildNodeUnitAllowQdq(
      qnn_model_wrapper, *reshape1, kOpTypeTranspose, node_to_node_unit, node_unit_to_qnn_node_group);
  if (transpose == nullptr) {
    return std::nullopt;
  }

  const OrtNodeUnit* reshape2 = GetChildNodeUnitAllowQdq(
      qnn_model_wrapper, *transpose, kOpTypeReshape, node_to_node_unit, node_unit_to_qnn_node_group);
  if (reshape2 == nullptr) {
    return std::nullopt;
  }

  return std::array<const OrtNodeUnit*, 3>{reshape1, transpose, reshape2};
}

std::optional<size_t> FindAdjacentMergeIndex(const std::vector<int64_t>& perm_rank5) {
  for (size_t p = 0; p + 1 < perm_rank5.size(); ++p) {
    if (perm_rank5[p + 1] == perm_rank5[p] + 1) {
      return p;
    }
  }
  return std::nullopt;
}

// A valid rank-5 perm is a permutation of [0,5). ORT validation should reject anything else,
// but check explicitly so a malformed perm can never produce an out-of-range merge index.
bool IsValidRank5Perm(const std::vector<int64_t>& perm) {
  if (perm.size() != kRank5) {
    return false;
  }
  bool seen[kRank5] = {};
  for (int64_t v : perm) {
    if (v < 0 || v >= static_cast<int64_t>(kRank5) || seen[static_cast<size_t>(v)]) {
      return false;
    }
    seen[static_cast<size_t>(v)] = true;
  }
  return true;
}

std::optional<size_t> ValidatePatternConditions(
    const OrtNodeUnit* reshape1,
    const OrtNodeUnit* transpose,
    const OrtNodeUnit* reshape2,
    const QnnModelWrapper& qnn_model_wrapper,
    [[maybe_unused]] const Ort::Logger& logger) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();

  if (reshape1->Inputs().size() < 2 || reshape2->Inputs().size() < 2 ||
      transpose->Inputs().empty() ||
      reshape1->Outputs().empty() || transpose->Outputs().empty() || reshape2->Outputs().empty()) {
    return std::nullopt;
  }

  // Check if reshape shape inputs are constants
  const OrtNodeUnitIODef& reshape1_input_1 = reshape1->Inputs()[1];
  const OrtNodeUnitIODef& reshape2_input_1 = reshape2->Inputs()[1];

  if (!qnn_model_wrapper.IsConstantInput(reshape1_input_1.name)) {
    return std::nullopt;
  }

  if (!qnn_model_wrapper.IsConstantInput(reshape2_input_1.name)) {
    return std::nullopt;
  }

  // Get tensor shapes
  size_t num_reshape1_inputs = 0;
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetNumInputs(&reshape1->GetNode(), &num_reshape1_inputs), ort_api, std::nullopt);
  std::vector<const OrtValueInfo*> reshape1_inputs(num_reshape1_inputs);
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetInputs(&reshape1->GetNode(), reshape1_inputs.data(), reshape1_inputs.size()), ort_api, std::nullopt);

  size_t num_reshape1_outputs = 0;
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetNumOutputs(&reshape1->GetNode(), &num_reshape1_outputs), ort_api, std::nullopt);
  std::vector<const OrtValueInfo*> reshape1_outputs(num_reshape1_outputs);
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetOutputs(&reshape1->GetNode(), reshape1_outputs.data(), reshape1_outputs.size()), ort_api, std::nullopt);

  size_t num_transpose_outputs = 0;
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetNumOutputs(&transpose->GetNode(), &num_transpose_outputs), ort_api, std::nullopt);
  std::vector<const OrtValueInfo*> transpose_outputs(num_transpose_outputs);
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetOutputs(&transpose->GetNode(), transpose_outputs.data(), transpose_outputs.size()), ort_api, std::nullopt);

  size_t num_reshape2_outputs = 0;
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetNumOutputs(&reshape2->GetNode(), &num_reshape2_outputs), ort_api, std::nullopt);
  std::vector<const OrtValueInfo*> reshape2_outputs(num_reshape2_outputs);
  RETURN_DEFAULT_IF_API_FAIL(ort_api.Node_GetOutputs(&reshape2->GetNode(), reshape2_outputs.data(), reshape2_outputs.size()), ort_api, std::nullopt);

  if (reshape1_inputs.empty() || reshape1_outputs.empty() ||
      transpose_outputs.empty() || reshape2_outputs.empty()) {
    return std::nullopt;
  }

  auto t0_shape = GetTensorShape(ort_api, reshape1_inputs[0]);
  auto t1_shape = GetTensorShape(ort_api, reshape1_outputs[0]);
  auto t2_shape = GetTensorShape(ort_api, transpose_outputs[0]);
  auto t3_shape = GetTensorShape(ort_api, reshape2_outputs[0]);

  if (!t0_shape.has_value() || !t1_shape.has_value() ||
      !t2_shape.has_value() || !t3_shape.has_value()) {
    return std::nullopt;
  }

  // Condition 1: Rank(t1) == Rank(t2) == 5
  if (t1_shape->size() != kRank5 || t2_shape->size() != kRank5) {
    return std::nullopt;
  }

  // Condition 2: Transpose perm must be a valid rank-5 permutation.
  OrtNodeAttrHelper transpose_helper(*transpose);
  std::vector<int64_t> perm = transpose_helper.Get(kAttrTransposePerm, std::vector<int64_t>{});
  if (!IsValidRank5Perm(perm)) {
    return std::nullopt;
  }

  // Condition 3: There must be an adjacent pair (p, p+1) in the rank-5 perm whose values are
  // consecutive (perm[p+1] == perm[p] + 1), so the two input dims they reference can be merged.
  std::optional<size_t> merge_perm_index = FindAdjacentMergeIndex(perm);
  if (!merge_perm_index.has_value()) {
    return std::nullopt;
  }

  // Condition 4: Rebuilt intermediates must stay internal. GetChildNodeUnitAllowQdq already rejects
  // graph-output intermediates, but guard explicitly so a future helper change cannot silently
  // rewrite a 5D graph output as 4D.
  if (qnn_model_wrapper.IsGraphOutput(reshape1->Outputs()[0].name) ||
      qnn_model_wrapper.IsGraphOutput(transpose->Outputs()[0].name)) {
    return std::nullopt;
  }

  // Condition 5: Reject per-axis / per-channel / blockwise QDQ on any rebuilt tensor.
  // Rank collapse would require remapping (or invalidating) the quantization axis: if the axis
  // sits after the merged dims it must shift down, and if it is one of the merged dims the
  // per-channel encoding may be unrepresentable on the rank-4 tensor. Per-tensor (and unquantized)
  // tensors carry no axis, so they are always safe.
  const OrtNodeUnitIODef& reshape1_input_def = reshape1->Inputs()[0];
  const OrtNodeUnitIODef& reshape1_output_def = reshape1->Outputs()[0];
  const OrtNodeUnitIODef& transpose_output_def = transpose->Outputs()[0];
  const OrtNodeUnitIODef& reshape2_output_def = reshape2->Outputs()[0];
  for (const OrtNodeUnitIODef* def : {&reshape1_input_def, &reshape1_output_def,
                                      &transpose_output_def, &reshape2_output_def}) {
    TensorInfo info = {};
    if (!qnn_model_wrapper.GetTensorInfo(*def, info).IsOK()) {
      return std::nullopt;
    }
    if (info.quant_param.IsPerChannel() || info.quant_param.IsLPBQ() ||
        info.quant_param.IsBlockQuantized()) {
      return std::nullopt;
    }
  }

  return merge_perm_index.value();
}

/// @brief Returns true if the backend accepts the original rank-5 Transpose as-is.
/// Validates with local wrappers only, so the model wrapper's tensor and param tables are left untouched.
bool IsRank5TransposeNativelySupported(const QnnModelWrapper& qnn_model_wrapper,
                                       const OrtNodeUnit* transpose,
                                       const Ort::Logger& logger) {
  QnnTensorWrapper input_tensor;
  QnnTensorWrapper output_tensor;
  if (!qnn_model_wrapper.MakeTensorWrapper(transpose->Inputs()[0], input_tensor).IsOK() ||
      !qnn_model_wrapper.MakeTensorWrapper(transpose->Outputs()[0], output_tensor).IsOK()) {
    return false;
  }

  OrtNodeAttrHelper transpose_helper(*transpose);
  const std::vector<int64_t> perm_rank5 = transpose_helper.Get(kAttrTransposePerm, std::vector<int64_t>{});
  std::vector<uint32_t> perm;
  perm.reserve(perm_rank5.size());
  for (int64_t v : perm_rank5) {
    perm.push_back(static_cast<uint32_t>(v));
  }
  QnnParamWrapper perm_param(transpose->Index(), transpose->Name(), QNN_OP_TRANSPOSE_PARAM_PERM,
                             {static_cast<uint32_t>(perm.size())}, std::move(perm));

  const bool supported = qnn_model_wrapper.ValidateQnnNode(transpose->Name(),
                                                           QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                           QNN_OP_TRANSPOSE,
                                                           {input_tensor.GetQnnTensor()},
                                                           {output_tensor.GetQnnTensor()},
                                                           {perm_param.GetQnnParam()})
                             .IsOK();
  if (supported) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                ("Rank5ToRank4Fusion skipped: rank-5 Transpose is natively supported: " + transpose->Name()).c_str());
  }
  return supported;
}

// Check whether Reshape preserves the two output dimensions selected for merging.
// Look for two adjacent input dimensions that satisfy both conditions:
// 1. Their sizes match the selected output dimensions, in the same order.
// 2. The product of all dimensions before the pair is the same in input and output.
//    This product is the prefix element count; an empty prefix has product 1.
// Examples (Reshape input -> output, followed by the Transpose permutation):
// - [1,6,5,64] -> [1,6,5,4,16], perm=[0,3,1,2,4]: the selected pair [6,5] has
//   prefix 1 on both sides, so it is preserved.
// - [4,6,5,16] -> [1,4,6,5,16], perm=[0,2,3,1,4]: [6,5] shifts from axes 1,2
//   to axes 2,3 but keeps prefix 4, so inserting the singleton still preserves the pair.
// - [1,12,12,8] -> [3,4,3,4,8], perm=[0,2,1,3,4]: window partitioning creates
//   the selected pair [4,8], which has no matching adjacent input pair, so it is not preserved.
// - [4,5,36] -> [2,3,4,5,6], perm=[2,3,0,1,4]: [4,5] matches in size, but its
//   input prefix is 1 and output prefix is 2*3=6, so it is not preserved.
// A preserved pair only skips fusion when the backend also accepts rank-5 (see TryFusion).
bool ReshapePreservesMergePair(const QnnModelWrapper& qnn_model_wrapper,
                               const OrtNodeUnit& reshape,
                               size_t merge_input_index) {
  std::vector<uint32_t> input_dims;
  std::vector<uint32_t> output_dims;
  if (!qnn_model_wrapper.GetOnnxShape(reshape.Inputs()[0].shape, input_dims) ||
      !qnn_model_wrapper.GetOnnxShape(reshape.Outputs()[0].shape, output_dims) ||
      merge_input_index + 1 >= output_dims.size()) {
    return false;
  }

  try {
    SafeInt<uint64_t> output_prefix = 1;
    for (size_t i = 0; i < merge_input_index; ++i) {
      output_prefix *= output_dims[i];
    }

    SafeInt<uint64_t> input_prefix = 1;
    for (size_t i = 0; i + 1 < input_dims.size(); ++i) {
      if (input_prefix == output_prefix &&
          input_dims[i] == output_dims[merge_input_index] &&
          input_dims[i + 1] == output_dims[merge_input_index + 1]) {
        return true;
      }
      input_prefix *= input_dims[i];
    }
  } catch (const std::runtime_error&) {
    // An overflowing prefix cannot establish that the reshape preserves this pair.
  }
  return false;
}

/// @brief Create or validate the QNN nodes with rank-4 tensors
Ort::Status CreateOrValidateOnQnn(
    QnnModelWrapper& qnn_model_wrapper,
    gsl::span<const OrtNodeUnit* const> node_units,
    size_t merge_perm_index,
    bool validate,
    const Ort::Logger& logger) {
  if (node_units.size() != 3 || node_units[0] == nullptr ||
      node_units[1] == nullptr || node_units[2] == nullptr) {
    return Ort::Status("Invalid Rank5ToRank4 pattern", OrtErrorCode::ORT_FAIL);
  }
  const OrtNodeUnit* reshape1 = node_units[0];
  const OrtNodeUnit* transpose = node_units[1];
  const OrtNodeUnit* reshape2 = node_units[2];

  if (reshape1->Inputs().empty() || reshape1->Outputs().empty() ||
      transpose->Outputs().empty() || reshape2->Outputs().empty()) {
    return Ort::Status("Invalid Rank5ToRank4 pattern", OrtErrorCode::ORT_FAIL);
  }

  // Get input and output definitions
  const OrtNodeUnitIODef& reshape1_input = reshape1->Inputs()[0];
  const OrtNodeUnitIODef& reshape1_output = reshape1->Outputs()[0];
  const OrtNodeUnitIODef& transpose_output = transpose->Outputs()[0];
  const OrtNodeUnitIODef& reshape2_output = reshape2->Outputs()[0];

  // Intermediates must stay internal: rewriting a 5D graph output as 4D corrupts the contract.
  if (qnn_model_wrapper.IsGraphOutput(reshape1_output.name) ||
      qnn_model_wrapper.IsGraphOutput(transpose_output.name)) {
    return Ort::Status("Rank5ToRank4 intermediates must not be graph outputs", OrtErrorCode::ORT_FAIL);
  }

  // Get original rank-5 shapes
  std::vector<uint32_t> t1_rank5_dims;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(reshape1_output.shape, t1_rank5_dims),
                ("Cannot get shape for " + reshape1_output.name).c_str());

  std::vector<uint32_t> t2_rank5_dims;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(transpose_output.shape, t2_rank5_dims),
                ("Cannot get shape for " + transpose_output.name).c_str());

  if (t1_rank5_dims.size() != kRank5 || t2_rank5_dims.size() != kRank5) {
    return Ort::Status("Expected rank-5 intermediate shapes", OrtErrorCode::ORT_FAIL);
  }

  // Get the rank-5 perm.
  OrtNodeAttrHelper transpose_helper(*transpose);
  std::vector<int64_t> perm_rank5 = transpose_helper.Get(kAttrTransposePerm, std::vector<int64_t>{});
  if (!IsValidRank5Perm(perm_rank5) || merge_perm_index + 1 >= kRank5) {
    return Ort::Status("Invalid rank-5 perm or merge index", OrtErrorCode::ORT_FAIL);
  }

  // Step 1: merge dims at input indices perm_rank5[merge_perm_index] and perm_rank5[merge_perm_index+1]
  // (which are consecutive input indices because perm[p+1] == perm[p] + 1).
  const int64_t merge_input_idx_a = perm_rank5[merge_perm_index];
  const int64_t merge_input_idx_b = perm_rank5[merge_perm_index + 1];
  if (merge_input_idx_b != merge_input_idx_a + 1 ||
      merge_input_idx_a < 0 || merge_input_idx_b >= static_cast<int64_t>(kRank5)) {
    return Ort::Status("Invalid rank-5 merge indices", OrtErrorCode::ORT_FAIL);
  }

  // Build the rank-4 t1 shape by merging t1_rank5[merge_input_idx_a] and t1_rank5[merge_input_idx_b].
  std::vector<uint32_t> t1_rank4_dims;
  t1_rank4_dims.reserve(kRank4);
  for (size_t i = 0; i < t1_rank5_dims.size(); ++i) {
    if (static_cast<int64_t>(i) == merge_input_idx_a) {
      // SafeInt throws on overflow; the fusion would otherwise emit a wrapped uint32_t dim.
      // The QNN EP's SafeInt handler (qnn_safeint.h) throws std::runtime_error, not the
      // upstream SafeIntException type.
      uint32_t merged = 0;
      try {
        merged = SafeInt<uint32_t>(t1_rank5_dims[i]) * t1_rank5_dims[i + 1];
      } catch (const std::runtime_error&) {
        return Ort::Status("Merged dim overflows uint32_t", OrtErrorCode::ORT_FAIL);
      }
      t1_rank4_dims.push_back(merged);
    } else if (static_cast<int64_t>(i) == merge_input_idx_b) {
      continue;
    } else {
      t1_rank4_dims.push_back(t1_rank5_dims[i]);
    }
  }

  // Build the rank-4 perm by removing position (merge_perm_index + 1) and shifting any value
  // > merge_input_idx_b down by one (since input index merge_input_idx_b is gone).
  std::vector<uint32_t> perm_rank4;
  perm_rank4.reserve(kRank4);
  for (size_t i = 0; i < perm_rank5.size(); ++i) {
    if (i == merge_perm_index + 1) {
      continue;
    }
    int64_t v = perm_rank5[i];
    if (v > merge_input_idx_b) {
      v--;
    }
    perm_rank4.push_back(static_cast<uint32_t>(v));
  }

  // Build the rank-4 t2 shape by applying perm_rank4 to t1_rank4_dims.
  std::vector<uint32_t> t2_rank4_dims;
  t2_rank4_dims.reserve(kRank4);
  if (t1_rank4_dims.size() != kRank4 || perm_rank4.size() != kRank4) {
    return Ort::Status("Invalid rank-4 fusion shapes", OrtErrorCode::ORT_FAIL);
  }
  for (uint32_t p : perm_rank4) {
    if (p >= t1_rank4_dims.size()) {
      return Ort::Status("Invalid rank-4 perm", OrtErrorCode::ORT_FAIL);
    }
    t2_rank4_dims.push_back(t1_rank4_dims[p]);
  }

  // Create Reshape1 input tensor wrapper.
  if (qnn_model_wrapper.IsQnnTensorWrapperExist(reshape1_input.name)) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Tensor already added, skip it: " + reshape1_input.name).c_str());
  } else {
    QnnTensorWrapper input_tensor_wrapper;
    RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(reshape1_input, input_tensor_wrapper));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(input_tensor_wrapper)),
                  "Failed to add the first Reshape's input tensor.");
  }

  // Create Reshape1 output tensor wrapper (rank-4).
  TensorInfo reshape1_output_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(reshape1_output, reshape1_output_info));

  QnnTensorWrapper reshape1_output_tensor_wrapper(reshape1_output.name,
                                                  QNN_TENSOR_TYPE_NATIVE,
                                                  reshape1_output_info.qnn_data_type,
                                                  std::move(reshape1_output_info.quant_param),
                                                  std::move(t1_rank4_dims));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(reshape1_output_tensor_wrapper)),
                "Failed to add the first Reshape's output tensor.");

  // Create Reshape1 node.
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(reshape1->Name()),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                QNN_OP_RESHAPE,
                                                {reshape1_input.name},
                                                {reshape1_output.name},
                                                {},
                                                validate),
                "Failed to add the first Reshape node.");

  // Create Transpose output tensor wrapper (rank-4).
  TensorInfo transpose_output_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(transpose_output, transpose_output_info));

  QnnTensorWrapper transpose_output_tensor_wrapper(transpose_output.name,
                                                   QNN_TENSOR_TYPE_NATIVE,
                                                   transpose_output_info.qnn_data_type,
                                                   std::move(transpose_output_info.quant_param),
                                                   std::move(t2_rank4_dims));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(transpose_output_tensor_wrapper)),
                "Failed to add Transpose's output tensor.");

  // Create Transpose perm parameter wrapper.
  QnnParamWrapper perm_param(transpose->Index(),
                             transpose->Name(),
                             QNN_OP_TRANSPOSE_PARAM_PERM,
                             {static_cast<uint32_t>(perm_rank4.size())},
                             std::move(perm_rank4));
  const std::string param_tensor_name = perm_param.GetParamTensorName();
  RETURN_IF_NOT(qnn_model_wrapper.AddParamWrapper(std::move(perm_param)), "Failed to add Transpose perm param.");

  // Create Transpose node.
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(transpose->Name()),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                QNN_OP_TRANSPOSE,
                                                {reshape1_output.name},
                                                {transpose_output.name},
                                                {param_tensor_name},
                                                validate),
                "Failed to add Transpose node.");

  // Create Reshape2 output tensor wrapper (original rank).
  TensorInfo reshape2_output_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(reshape2_output, reshape2_output_info));

  Qnn_TensorType_t reshape2_output_tensor_type = qnn_model_wrapper.IsGraphOutput(reshape2_output.name)
                                                     ? QNN_TENSOR_TYPE_APP_READ
                                                     : QNN_TENSOR_TYPE_NATIVE;
  QnnTensorWrapper reshape2_output_tensor_wrapper(reshape2_output.name,
                                                  reshape2_output_tensor_type,
                                                  reshape2_output_info.qnn_data_type,
                                                  std::move(reshape2_output_info.quant_param),
                                                  std::move(reshape2_output_info.shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(reshape2_output_tensor_wrapper)),
                "Failed to add the second Reshape's output tensor.");

  // Create Reshape2 node.
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(reshape2->Name()),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                QNN_OP_RESHAPE,
                                                {transpose_output.name},
                                                {reshape2_output.name},
                                                {},
                                                validate),
                "Failed to add the second Reshape node.");

  return Ort::Status();
}

}  // namespace

std::unique_ptr<IQnnNodeGroup> Rank5ToRank4Fusion::TryFusion(
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& reshape1_node_unit,
    const MapNodeToNodeUnit& node_to_node_unit,
    const MapNodeUnitToGroup& node_unit_to_qnn_node_group,
    const Ort::Logger& logger) {
  std::optional<std::array<const OrtNodeUnit*, 3>> pattern = MatchRank5ToRank4Pattern(
      qnn_model_wrapper, &reshape1_node_unit, node_to_node_unit, node_unit_to_qnn_node_group, logger);

  if (!pattern.has_value()) {
    return nullptr;
  }

  const OrtNodeUnit* reshape1 = pattern->at(0);
  const OrtNodeUnit* transpose = pattern->at(1);
  const OrtNodeUnit* reshape2 = pattern->at(2);

  auto merge_perm_index = ValidatePatternConditions(reshape1, transpose, reshape2, qnn_model_wrapper, logger);
  if (!merge_perm_index.has_value()) {
    return nullptr;
  }

  // Avoid flattening a pair of axes that Reshape1 already preserves, if the backend can keep
  // the original layout. Newly split axes (including the window-partition pattern)
  // still get the rank-4 optimization, even when rank-5 Transpose is supported.
  OrtNodeAttrHelper transpose_helper(*transpose);
  const auto perm = transpose_helper.Get(kAttrTransposePerm, std::vector<int64_t>{});
  if (ReshapePreservesMergePair(qnn_model_wrapper, *reshape1,
                                static_cast<size_t>(perm[merge_perm_index.value()])) &&
      IsRank5TransposeNativelySupported(qnn_model_wrapper, transpose, logger)) {
    return nullptr;
  }

  if (!CreateOrValidateOnQnn(qnn_model_wrapper, pattern.value(), merge_perm_index.value(),
                             /*validate=*/true, logger)
           .IsOK()) {
    return nullptr;
  }

  return std::make_unique<Rank5ToRank4Fusion>(pattern.value(), merge_perm_index.value());
}

gsl::span<const OrtNodeUnit* const> Rank5ToRank4Fusion::GetNodeUnits() const {
  return gsl::span<const OrtNodeUnit* const>{node_units_.data(), node_units_.size()};
}

Ort::Status Rank5ToRank4Fusion::IsSupported(
    QnnModelWrapper& qnn_model_wrapper, [[maybe_unused]] const Ort::Logger& logger) const {
  return CreateOrValidateOnQnn(qnn_model_wrapper, GetNodeUnits(), merge_perm_index_,
                               /*validate=*/true, logger);
}

Ort::Status Rank5ToRank4Fusion::AddToModelBuilder(
    QnnModelWrapper& qnn_model_wrapper, [[maybe_unused]] const Ort::Logger& logger) const {
  return CreateOrValidateOnQnn(qnn_model_wrapper, GetNodeUnits(), merge_perm_index_,
                               /*validate=*/false, logger);
}

}  // namespace qnn
}  // namespace onnxruntime
