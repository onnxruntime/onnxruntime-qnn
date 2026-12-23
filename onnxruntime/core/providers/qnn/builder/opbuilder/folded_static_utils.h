// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <gsl/gsl>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

// Cap folded STATIC outputs (DLC bloat). DQQ scales are scalar, so a large fold only bloats the DLC.
inline constexpr size_t kFoldedStaticMaxBytes = 1024 * 1024;  // 1 MiB

// Chaining without a global set: a STATIC wrapper is initializer-backed or fold-derived.
inline bool IsFoldedStaticTensor(const QnnModelWrapper& qnn_model_wrapper, const std::string& tensor_name) {
  return qnn_model_wrapper.IsQnnTensorWrapperExist(tensor_name) &&
         qnn_model_wrapper.GetQnnTensorWrapper(tensor_name).GetTensorType() == QNN_TENSOR_TYPE_STATIC;
}

inline bool IsConstantOrFoldedStatic(const QnnModelWrapper& qnn_model_wrapper, const std::string& tensor_name) {
  return qnn_model_wrapper.IsConstantInput(tensor_name) || IsFoldedStaticTensor(qnn_model_wrapper, tensor_name);
}

inline Ort::Status GetConstantOrFoldedBytes(QnnModelWrapper& qnn_model_wrapper,
                                            const std::string& tensor_name,
                                            /*out*/ std::vector<uint8_t>& bytes) {
  if (qnn_model_wrapper.IsConstantInput(tensor_name)) {
    const OrtValueInfo* init = qnn_model_wrapper.GetConstantTensor(tensor_name);
    RETURN_IF(init == nullptr, "Constant initializer not found for tensor.");
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(init, bytes));
    ONNXTensorElementDataType onnx_data_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    RETURN_IF_ERROR(utils::GetOnnxTensorElemDataType(init, onnx_data_type));
    utils::SignExtendUnpackedSubByteData(onnx_data_type, gsl::make_span(bytes));
    return Ort::Status();
  }
  RETURN_IF(!IsFoldedStaticTensor(qnn_model_wrapper, tensor_name),
            "Tensor is not a constant initializer or folded static tensor.");
  const QnnTensorWrapper& wrapper = qnn_model_wrapper.GetQnnTensorWrapper(tensor_name);
  const Qnn_ClientBuffer_t& buf = GetQnnTensorClientBuf(wrapper.GetQnnTensor());
  const uint8_t* data_ptr = reinterpret_cast<const uint8_t*>(buf.data);
  RETURN_IF(data_ptr == nullptr && buf.dataSize != 0, "Folded static tensor has null data.");
  bytes.assign(data_ptr, data_ptr + buf.dataSize);
  return Ort::Status();
}

// Returns true if `node_unit` is a single-node DequantizeLinear/QuantizeLinear whose input 0 is a constant
// initializer or a previously folded STATIC tensor, i.e. it is a candidate for compile-time folding.
// This only checks the structural preconditions; the Fold* functions below may still fail (e.g. size cap).
bool CanFoldConstantQdq(const QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit);

// Folds a DequantizeLinear over a constant (or folded static) input at compile time.
//
// Computes `(q + offset) * scale` per element (QNN convention: offset = -zero_point), supporting per-tensor and
// per-channel quantization and 8/16/32-bit fixed-point inputs. On success, registers a STATIC FLOAT_32 tensor under
// the DQ output name, so consumers read a constant float tensor and no runtime Dequantize op is emitted.
//
// Returns an error (and adds nothing to the model wrapper) if the input has no quantization params, the output is
// not FLOAT_32, the folded output exceeds kFoldedStaticMaxBytes, or the input data is inconsistent with its shape.
// Callers that can fall back to normal lowering should treat an error as "do not fold".
// Callers should check CanFoldConstantQdq() first.
Ort::Status FoldConstantDequantizeLinear(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit);

// Folds a QuantizeLinear over a constant (or folded static) FLOAT_32 input at compile time.
//
// Quantizes the data with the Q output's scale/zero-point (per-tensor or per-channel) and registers a STATIC tensor
// with the quantized dtype and quantization params under the Q output name.
//
// Returns an error (and adds nothing to the model wrapper) if the output has no quantization params, the input is
// not FLOAT_32, the quantized output exceeds kFoldedStaticMaxBytes, or the input data is inconsistent with its shape.
// Callers should check CanFoldConstantQdq() first.
Ort::Status FoldConstantQuantizeLinear(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit);

}  // namespace qnn
}  // namespace onnxruntime
