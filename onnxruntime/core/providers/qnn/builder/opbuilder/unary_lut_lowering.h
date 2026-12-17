// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/opbuilder/unary_lut.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {
namespace unary_lowering {

// Shared QNN graph-building helpers for single-input unary op builders that lower to a lookup table or a short chain.

inline Ort::Status AddStaticTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& name,
                                   Qnn_DataType_t data_type, QnnQuantParamsWrapper&& quant_params,
                                   std::vector<uint32_t>&& shape, std::vector<uint8_t>&& data) {
  QnnTensorWrapper wrapper(name, QNN_TENSOR_TYPE_STATIC, data_type, std::move(quant_params),
                           std::move(shape), std::move(data));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(wrapper)), "Failed to add static tensor.");
  return Ort::Status();
}

inline Ort::Status AddNativeTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& name,
                                   Qnn_DataType_t data_type, QnnQuantParamsWrapper&& quant_params,
                                   std::vector<uint32_t>&& shape) {
  QnnTensorWrapper wrapper(name, QNN_TENSOR_TYPE_NATIVE, data_type, std::move(quant_params), std::move(shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(wrapper)), "Failed to add native tensor.");
  return Ort::Status();
}

inline Ort::Status AddOutputTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& output_name,
                                   const TensorInfo& output_info) {
  const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(output_name);
  const Qnn_TensorType_t tensor_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
  QnnTensorWrapper wrapper(output_name, tensor_type, output_info.qnn_data_type, output_info.quant_param.Copy(),
                           std::vector<uint32_t>(output_info.shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(wrapper)), "Failed to add output tensor.");
  return Ort::Status();
}

// Builds the raw bytes of a single float-typed scalar (FP32 or FP16).
inline Ort::Status MakeFloatScalarBytes(Qnn_DataType_t qnn_data_type, float value, std::vector<uint8_t>& bytes) {
  if (qnn_data_type == QNN_DATATYPE_FLOAT_16) {
    Ort::Float16_t half(value);
    bytes.resize(sizeof(Ort::Float16_t));
    std::memcpy(bytes.data(), &half.val, sizeof(Ort::Float16_t));
    return Ort::Status();
  }
  RETURN_IF_NOT(qnn_data_type == QNN_DATATYPE_FLOAT_32, "Unexpected float data type.");
  bytes.resize(sizeof(float));
  std::memcpy(bytes.data(), &value, sizeof(float));
  return Ort::Status();
}

// 8-bit LUT lowering of a unary op `fn` (double -> double): Cast(input -> INT_32) -> Gather(static 256-entry table,
// indices). Requires per-tensor u8/s8 input and output encodings with constant scale and zero-point.
template <typename UnaryFn>
Ort::Status AddLut8BitLowering(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                               const std::string& input_name, const TensorInfo& input_info,
                               const TensorInfo& output_info, UnaryFn fn, const std::string& op_name,
                               bool do_op_validation) {
  const bool is_signed = input_info.qnn_data_type == QNN_DATATYPE_SFIXED_POINT_8;

  float in_scale = 0.0f;
  int32_t in_offset = 0;
  RETURN_IF_ERROR(input_info.quant_param.GetPerTensorScaleOffset(in_scale, in_offset));
  float out_scale = 0.0f;
  int32_t out_offset = 0;
  RETURN_IF_ERROR(output_info.quant_param.GetPerTensorScaleOffset(out_scale, out_offset));
  RETURN_IF_NOT(out_scale > 0.0f && in_scale > 0.0f, (op_name + ": quantization scales must be positive.").c_str());

  // Out-of-domain entries follow QuantizeClamped in unary_lut.h: NaN quantizes to the output zero-point.
  std::vector<uint8_t> table_bytes = BuildUnaryLut8Bit(fn, in_scale, in_offset, out_scale, out_offset, is_signed);

  const std::string table_name = utils::NodeUnitBaseName(node_unit) + "_lut";
  RETURN_IF_ERROR(AddStaticTensor(qnn_model_wrapper, table_name, output_info.qnn_data_type,
                                  output_info.quant_param.Copy(),
                                  std::vector<uint32_t>{static_cast<uint32_t>(kUnaryLut8BitSize)},
                                  std::move(table_bytes)));

  // The HTP Cast returns the stored 0..255 value for both u8 and s8 (s8 is stored biased by +128 in [0, 255]), so it
  // indexes the table directly; no shift is needed. Guarded on device by the u8 and s8 op tests.
  const std::string indices_name = utils::NodeUnitBaseName(node_unit) + "_idx_cast";
  RETURN_IF_ERROR(qnn_model_wrapper.AddCastNode(utils::UniqueNameGenerator().New(node_unit, "_Cast"),
                                                input_name, indices_name, QNN_TENSOR_TYPE_NATIVE,
                                                QNN_DATATYPE_INT_32, QnnQuantParamsWrapper(),
                                                std::vector<uint32_t>(input_info.shape), do_op_validation));

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  std::vector<std::string> gather_params;
  RETURN_IF_ERROR(AddQnnScalar<int32_t>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(), 0,
                                        QNN_OP_GATHER_PARAM_AXIS, gather_params));
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, "_Gather"),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_GATHER,
                                                {table_name, indices_name}, {output_name},
                                                std::move(gather_params), do_op_validation),
                (op_name + ": failed to create Gather node.").c_str());
  return Ort::Status();
}

}  // namespace unary_lowering
}  // namespace qnn
}  // namespace onnxruntime
