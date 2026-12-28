// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/opbuilder/folded_static_utils.h"

#include <cstring>
#include <gsl/gsl>
#include <optional>
#include <utility>
#include <vector>

#include <SafeInt.hpp>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_op_types.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

namespace {

Ort::Status ComputeNumElements(gsl::span<const uint32_t> shape, /*out*/ size_t& num_elems) {
  size_t total = 1;
  for (uint32_t d : shape) {
    RETURN_IF_NOT(SafeMultiply(total, static_cast<size_t>(d), total),
                  "Tensor shape element count overflows size_t.");
  }
  num_elems = total;
  return Ort::Status();
}

Ort::Status UnpackQuantParams(QnnModelWrapper& qnn_model_wrapper,
                              const OrtNodeUnitIODef::QuantParam& quant_param,
                              /*out*/ std::vector<float>& scales,
                              /*out*/ std::vector<int32_t>& offsets) {
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackScales(quant_param.scale, scales));
  if (quant_param.zero_point != nullptr) {
    ONNXTensorElementDataType zp_type;
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackZeroPoints(quant_param.zero_point, offsets, zp_type));
  } else {
    offsets.assign(scales.size(), 0);
  }
  return Ort::Status();
}

Ort::Status ResolvePerChannelAxis(const QnnModelWrapper& qnn_model_wrapper,
                                  const OrtNodeUnitIODef& io_def,
                                  /*out*/ std::optional<int64_t>& axis) {
  bool is_per_chan = false;
  int64_t per_chan_axis = 0;
  RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(io_def, is_per_chan, per_chan_axis));
  axis = is_per_chan ? std::optional<int64_t>(per_chan_axis) : std::nullopt;
  return Ort::Status();
}

}  // namespace

bool CanFoldConstantQdq(const QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit) {
  if (node_unit.UnitType() != OrtNodeUnit::Type::SingleNode) {
    return false;
  }
  const std::string& op_type = node_unit.OpType();
  if (op_type != kOpDequantizeLinear && op_type != kOpQuantizeLinear) {
    return false;
  }
  if (node_unit.Inputs().empty()) {
    return false;
  }
  return IsConstantOrFoldedStatic(qnn_model_wrapper, node_unit.Inputs()[0].name);
}

Ort::Status FoldConstantDequantizeLinear(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit) {
  const auto& input_def = node_unit.Inputs()[0];
  const auto& output_def = node_unit.Outputs()[0];
  RETURN_IF(!input_def.quant_param.has_value(), "DQ input has no quant param.");

  TensorInfo output_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(output_def, output_info));
  RETURN_IF(output_info.qnn_data_type != QNN_DATATYPE_FLOAT_32,
            "Folded DequantizeLinear only supports float32 output.");

  size_t num_elems = 0;
  RETURN_IF_ERROR(ComputeNumElements(gsl::make_span(output_info.shape), num_elems));
  RETURN_IF(num_elems > kFoldedStaticMaxBytes / sizeof(float),
            "DequantizeLinear output too large to fold.");

  std::vector<uint8_t> quant_bytes;
  RETURN_IF_ERROR(GetConstantOrFoldedBytes(qnn_model_wrapper, input_def.name, quant_bytes));

  TensorInfo input_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(input_def, input_info));

  std::vector<float> scales;
  std::vector<int32_t> offsets;
  RETURN_IF_ERROR(UnpackQuantParams(qnn_model_wrapper, *input_def.quant_param, scales, offsets));

  std::vector<float> fp32_data(num_elems);
  std::optional<int64_t> axis;
  RETURN_IF_ERROR(ResolvePerChannelAxis(qnn_model_wrapper, input_def, axis));
  RETURN_IF_ERROR(utils::DequantizePerChannel(gsl::make_span(quant_bytes), gsl::make_span(input_info.shape),
                                              gsl::make_span(scales), gsl::make_span(offsets),
                                              gsl::make_span(fp32_data), input_info.qnn_data_type, axis));

  std::vector<uint8_t> output_bytes(fp32_data.size() * sizeof(float));
  std::memcpy(output_bytes.data(), fp32_data.data(), output_bytes.size());

  QnnTensorWrapper out_wrapper(output_def.name, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_32,
                               QnnQuantParamsWrapper(), std::vector<uint32_t>(output_info.shape),
                               std::move(output_bytes));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(out_wrapper)),
                "Failed to add folded DequantizeLinear output tensor.");
  return Ort::Status();
}

Ort::Status FoldConstantQuantizeLinear(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit) {
  const auto& input_def = node_unit.Inputs()[0];
  const auto& output_def = node_unit.Outputs()[0];
  RETURN_IF(!output_def.quant_param.has_value(), "Q output has no quant param.");

  std::vector<uint8_t> input_bytes;
  RETURN_IF_ERROR(GetConstantOrFoldedBytes(qnn_model_wrapper, input_def.name, input_bytes));

  TensorInfo input_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(input_def, input_info));
  RETURN_IF(input_info.qnn_data_type != QNN_DATATYPE_FLOAT_32,
            "Folded QuantizeLinear only supports float32 input.");

  size_t num_elems = 0;
  RETURN_IF_ERROR(ComputeNumElements(gsl::make_span(input_info.shape), num_elems));
  RETURN_IF(input_bytes.size() != SafeInt<size_t>(num_elems) * sizeof(float),
            "QuantizeLinear input byte size mismatch with shape.");
  gsl::span<const float> fp32_input(reinterpret_cast<const float*>(input_bytes.data()), num_elems);

  std::vector<float> scales;
  std::vector<int32_t> offsets;
  RETURN_IF_ERROR(UnpackQuantParams(qnn_model_wrapper, *output_def.quant_param, scales, offsets));

  TensorInfo output_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(output_def, output_info));

  std::optional<int64_t> axis;
  RETURN_IF_ERROR(ResolvePerChannelAxis(qnn_model_wrapper, output_def, axis));

  const size_t total_bytes = utils::GetQnnTensorDataSizeInBytes(num_elems, output_info.qnn_data_type);
  RETURN_IF(total_bytes > kFoldedStaticMaxBytes, "QuantizeLinear output too large to fold.");
  std::vector<uint8_t> quant_bytes(total_bytes);
  RETURN_IF_ERROR(utils::QuantizeData(fp32_input, gsl::make_span(input_info.shape),
                                      gsl::make_span(scales), gsl::make_span(offsets),
                                      gsl::make_span(quant_bytes), output_info.qnn_data_type, axis));

  QnnTensorWrapper out_wrapper(output_def.name, QNN_TENSOR_TYPE_STATIC, output_info.qnn_data_type,
                               std::move(output_info.quant_param), std::vector<uint32_t>(output_info.shape),
                               std::move(quant_bytes));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(out_wrapper)),
                "Failed to add folded QuantizeLinear output tensor.");
  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
