// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

// Explicitly requantize before Pad/Reshape so data movement only copies codes
// expressed in the output encoding, including an optional Pad StridedSlice.
inline Ort::Status RequantizeDataMovementInput(QnnModelWrapper& model, const OrtNodeUnit& node,
                                               std::vector<std::string>& input_names, bool do_op_validation,
                                               bool preserve_nearly_equal_scale = false) {
  if (!IsNpuBackend(model.GetQnnBackendType()) || input_names.size() != 1 || node.Outputs().size() != 1) {
    return Ort::Status();
  }
  const auto& input = model.GetQnnTensorWrapper(input_names[0]);
  const auto& input_quant = input.GetQnnQuantParams();
  TensorInfo output{};
  RETURN_IF_ERROR(model.GetTensorInfo(node.Outputs()[0], output));
  // Intentionally limited to ordinary SCALE_OFFSET encodings. INT4/UINT4 use
  // BW_SCALE_OFFSET and are outside this workaround's validated scope; their
  // Pad/Reshape/Convert backend support and numerical behavior require separate testing.
  // Keep IsPerTensor's include_bw=false default; do not read BW union members
  // through scaleOffsetEncoding.
  if (!input_quant.IsPerTensor() || !output.quant_param.IsPerTensor() ||
      input.GetTensorDataType() != output.qnn_data_type) {
    return Ort::Status();
  }
  const auto& in = input_quant.Get().scaleOffsetEncoding;
  const auto& out = output.quant_param.Get().scaleOffsetEncoding;
  if (in.scale == out.scale && in.offset == out.offset) {
    return Ort::Status();
  }
  // Reshape already synchronizes nearly equal scales in its output override.
  // Retain that existing optimization when zero points match.
  if (preserve_nearly_equal_scale && in.offset == out.offset && std::abs(in.scale - out.scale) <= 1e-9f) {
    return Ort::Status();
  }
  const std::string converted = utils::UniqueNameGenerator().New(node, "_requantized_input");
  QnnTensorWrapper tensor(converted, QNN_TENSOR_TYPE_NATIVE, output.qnn_data_type,
                          output.quant_param.Copy(), std::vector<uint32_t>(input.GetTensorDims()));
  RETURN_IF_NOT(model.AddTensorWrapper(std::move(tensor)), "Failed to add data-movement requantization tensor.");
  RETURN_IF_NOT(model.CreateQnnNode(converted, QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_CONVERT,
                                    {input_names[0]}, {converted}, {}, do_op_validation),
                "Failed to add data-movement requantization node.");
  input_names[0] = converted;
  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
