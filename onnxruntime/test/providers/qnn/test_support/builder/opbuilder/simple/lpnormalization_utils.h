// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "QnnOpDef.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/lpnormalization_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline TestInputDef<float> MakeLpNormalizationInput() {
  return {{1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8)};
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeLpNormalizationAttributes() {
  return {MakeAttribute("axis", kLpNormalizationAxis), MakeAttribute("p", kLpNormalizationOrder)};
}

inline GetTestModelFn BuildLpNormalizationModel() {
  return BuildOpTestCase<float>("LpNormalization_node", "LpNormalization",
                                {MakeLpNormalizationInput()}, {}, MakeLpNormalizationAttributes());
}

template <typename QType>
GetTestQDQModelFn<QType> BuildLpNormalizationQDQModel() {
  return BuildQDQOpTestCase<QType>("LpNormalization_node", "LpNormalization", {MakeLpNormalizationInput()}, {},
                                   MakeLpNormalizationAttributes(), kOnnxDomain, std::is_same_v<QType, uint16_t>);
}

template <typename QType>
void AssertLpNormalizationGraph(const nlohmann::json& json, const QuantParams<QType>& output) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* norm = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_L2_NORM) {
      ASSERT_EQ(norm, nullptr);
      norm = &node;
    }
  }
  ASSERT_NE(norm, nullptr);
  ASSERT_EQ(norm->at("input_names").size(), 1u);
  ASSERT_EQ(norm->at("output_names").size(), 1u);
  EXPECT_EQ(norm->at("scalar_params").at(QNN_OP_L2_NORM_PARAM_AXIS).at(std::to_string(QNN_DATATYPE_UINT_32)), 3u);
  const auto input_name = norm->at("input_names").at(0).get<std::string>();
  const auto output_name = norm->at("output_names").at(0).get<std::string>();
  constexpr auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  const std::vector<int64_t> shape{1, 2, 2, 2};
  AssertQnnGraphTensor(tensors.at(input_name), shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), shape, dtype);
  AssertQnnGraphTensor(tensors.at("quant_input_defs_0"), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("qdq_out_dq_out"), shape, QNN_DATATYPE_FLOAT_32);
  size_t quantized = 0;
  size_t dequantized = 0;
  for (const auto& node : nodes) {
    quantized += node.at("type") == QNN_OP_QUANTIZE &&
                 node.at("input_names") == nlohmann::json::array({"quant_input_defs_0"}) &&
                 node.at("output_names") == nlohmann::json::array({input_name});
    dequantized += node.at("type") == QNN_OP_DEQUANTIZE &&
                   node.at("input_names") == nlohmann::json::array({output_name}) &&
                   node.at("output_names") == nlohmann::json::array({"qdq_out_dq_out"});
  }
  EXPECT_EQ(quantized, 1u);
  EXPECT_EQ(dequantized, 1u);
  auto assert_encoding = [&](const std::string& name, const QuantParams<QType>& params) {
    const auto& quant = tensors.at(name).at("quant_params");
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
  };
  assert_encoding(input_name, GetTestInputQuantParams<QType>(MakeLpNormalizationInput()));
  assert_encoding(output_name, output);
}

}  // namespace onnxruntime::test
