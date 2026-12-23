// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

#include "onnxruntime_cxx_api.h"
#include "QnnOpDef.h"
#include "test/providers/qnn/test_support/builder/opbuilder/clip/clip_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime::test {

inline float MakeClipBound(std::optional<float> value, ONNXTensorElementDataType dtype, bool is_min) {
  if (!value) return is_min ? std::numeric_limits<float>::lowest() : std::numeric_limits<float>::max();
  float result = *value;
  if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) result = static_cast<float>(static_cast<int32_t>(result));
  if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) result = Ort::Float16_t(result).ToFloat();
  return is_min ? std::max(result, std::numeric_limits<float>::lowest())
                : std::min(result, std::numeric_limits<float>::max());
}

inline float MakeClipQuantizedBound(std::optional<QuantScalarSpec> value,
                                    ONNXTensorElementDataType dtype, bool is_min) {
  if (!value) return MakeClipBound({}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, is_min);
  const uint32_t raw = dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                           ? static_cast<uint8_t>(value->raw)
                           : static_cast<uint16_t>(value->raw);
  const uint32_t zero_point = dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                                  ? static_cast<uint8_t>(value->zp)
                                  : static_cast<uint16_t>(value->zp);
  return MakeClipBound(static_cast<float>((static_cast<double>(raw) - zero_point) * value->scale),
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, is_min);
}

// Rank-4 Accuracy uses the exact deterministic [-10,10] input endpoints. Its
// clipped output endpoints determine QDQ calibration; the common computation
// preserves asymmetric float arithmetic and rounding in both owners.
inline std::pair<QdqDataSpec, QdqDataSpec> MakeClipQDQFloatGraphParams(const ClipQDQFloatSpec& spec) {
  if (spec.graph_io_data) return {*spec.graph_io_data, *spec.graph_io_data};
  const auto type = spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16
                        ? QnnTestQuantType::UInt16
                        : QnnTestQuantType::UInt8;
  const auto input = ComputeTestQparams(-10.0f, 10.0f, type);
  const float min_value = MakeClipBound(spec.min_val, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, true);
  const float max_value = MakeClipBound(spec.max_val, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, false);
  const auto output = ComputeTestQparams(std::clamp(-10.0f, min_value, max_value),
                                         std::clamp(10.0f, min_value, max_value), type);
  return {{input.scale, input.zero_point}, {output.scale, output.zero_point}};
}

inline void AssertClipGraph(const nlohmann::json& json, const std::vector<int64_t>& shape,
                            ONNXTensorElementDataType dtype, float min_value, float max_value,
                            std::optional<QdqDataSpec> input_params = {},
                            std::optional<QdqDataSpec> output_params = {}, bool quantized_graph_io = false) {
  const auto& graph = json.at("graph");
  const nlohmann::json* clip = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == QNN_OP_RELU_MIN_MAX) {
      ASSERT_EQ(clip, nullptr);
      clip = &node;
    }
  }
  ASSERT_NE(clip, nullptr);
  ASSERT_EQ(clip->at("input_names").size(), 1u);
  ASSERT_EQ(clip->at("output_names").size(), 1u);
  const auto input_name = clip->at("input_names")[0].get<std::string>();
  const auto output_name = clip->at("output_names")[0].get<std::string>();
  EXPECT_NE(input_name, output_name);
  const auto& input = graph.at("tensors").at(input_name);
  const auto& output = graph.at("tensors").at(output_name);
  uint32_t qnn_dtype = QNN_DATATYPE_FLOAT_32;
  uint32_t boundary_dtype = QNN_DATATYPE_FLOAT_32;
  if (input_params) {
    ASSERT_TRUE(dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 || dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
    qnn_dtype = dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16;
    ASSERT_TRUE(output_params.has_value());
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(input, input_params->scale, -static_cast<int32_t>(input_params->zp)));
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(output, output_params->scale, -static_cast<int32_t>(output_params->zp)));
    if (quantized_graph_io) {
      boundary_dtype = qnn_dtype;
      EXPECT_EQ(input.at("type"), QNN_TENSOR_TYPE_APP_WRITE);
      EXPECT_EQ(output.at("type"), QNN_TENSOR_TYPE_APP_READ);
    }
  } else {
    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) qnn_dtype = boundary_dtype = QNN_DATATYPE_INT_32;
    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) qnn_dtype = boundary_dtype = QNN_DATATYPE_FLOAT_16;
    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      qnn_dtype = input.at("data_type").get<uint32_t>();
      ASSERT_TRUE(qnn_dtype == QNN_DATATYPE_FLOAT_32 || qnn_dtype == QNN_DATATYPE_BFLOAT_16);
    }
    EXPECT_EQ(input.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(output.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
  AssertQnnGraphTensor(input, shape, qnn_dtype);
  AssertQnnGraphTensor(output, shape, qnn_dtype);
  const auto& params = clip->at("scalar_params");
  EXPECT_FLOAT_EQ(params.at(QNN_OP_RELU_MIN_MAX_PARAM_MIN_VALUE).at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), min_value);
  EXPECT_FLOAT_EQ(params.at(QNN_OP_RELU_MIN_MAX_PARAM_MAX_VALUE).at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), max_value);
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_name, true, shape, boundary_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, output_name, false, shape, boundary_dtype));
}

inline void AssertClipGraph(const nlohmann::json& json, const ClipSpec& spec) {
  AssertClipGraph(json, spec.shape, spec.dtype, MakeClipBound(spec.min_val, spec.dtype, true),
                  MakeClipBound(spec.max_val, spec.dtype, false));
}

}  // namespace onnxruntime::test
