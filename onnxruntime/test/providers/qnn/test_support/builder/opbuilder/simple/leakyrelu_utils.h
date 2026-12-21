// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>

#include "QnnTypes.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {

// Use the same range-derived quantization as the legacy numerical helpers.
inline QnnTestQparams MakeLeakyReluInputQuantParams(const LeakyReluSpec& spec) {
  return ComputeTestQparams(spec.input_data, QnnTestQuantType::UInt8);
}

inline QnnTestQparams MakeLeakyReluOutputQuantParams(const LeakyReluSpec& spec) {
  auto output = spec.input_data;
  for (auto& value : output) {
    if (value < 0.0f) value *= spec.alpha;
  }
  return ComputeTestQparams(output, QnnTestQuantType::UInt8);
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {

// Models the operator boundary after QDQ grouping; no numerical inference.
// Keep this helper local to the translation unit that owns its initializer registry.
inline MockNodeUnit MakeLeakyReluNode(const LeakyReluSpec& spec, bool explicit_alpha = true) {
  const int since_version = spec.opset < 16 ? 6 : 16;
  std::vector<FakeOpAttr> attrs;
  if (explicit_alpha) attrs.push_back(FakeOpAttr::MakeFloat("alpha", spec.alpha));
  g_mock_init_reg.clear();
  if (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    const auto input_params = MakeLeakyReluInputQuantParams(spec);
    const auto output_params = MakeLeakyReluOutputQuantParams(spec);
    auto input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
    auto input_zp = g_mock_init_reg.AddScalarUint8("input_zp", static_cast<uint8_t>(input_params.zero_point));
    auto output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
    auto output_zp = g_mock_init_reg.AddScalarUint8("output_zp", static_cast<uint8_t>(output_params.zero_point));
    auto input = MakeMockQDQIODef("data", spec.dtype, spec.shape, input_scale, input_zp);
    auto output = MakeMockQDQIODef("output", spec.dtype, spec.shape, output_scale, output_zp);
    return MakeMockQDQNodeUnit("LeakyRelu", {input}, {output}, "LeakyRelu_node", "", since_version, 0,
                               std::move(attrs));
  }
  return MakeMockNodeUnit("LeakyRelu", {MakeMockIODef("data", spec.dtype, spec.shape)},
                          {MakeMockIODef("output", spec.dtype, spec.shape)}, "LeakyRelu_node", "",
                          since_version, 0, std::move(attrs));
}

}  // namespace
#endif

// Check the same translation contract in direct snapshots and session dumps.
inline void AssertLeakyReluGraph(const nlohmann::json& json, const LeakyReluSpec& spec,
                                 bool full_session = false) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const bool quantized = spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const bool wrapped = full_session && quantized;
  ASSERT_EQ(nodes.size(), wrapped ? 3u : 1u);
  const auto GetNodeByType = [&](const char* type) {
    return std::find_if(nodes.cbegin(), nodes.cend(), [&](const auto& node) {
      return node.at("type") == type;
    });
  };
  const auto node_it = GetNodeByType("Prelu");
  ASSERT_NE(node_it, nodes.cend());
  const auto& node = node_it.value();
  ASSERT_EQ(node.at("input_names").size(), 2u);
  ASSERT_EQ(node.at("output_names").size(), 1u);
  EXPECT_EQ(node.at("type"), "Prelu");
  EXPECT_TRUE(node.at("scalar_params").empty());
  EXPECT_TRUE(node.at("tensor_params").empty());
  const auto& tensors = graph.at("tensors");
  const std::string input_name = full_session ? (quantized ? "qdq_in0_q_out" : "input_defs_1_0") : "data";
  const std::string output_name = full_session ? (quantized ? "qdq_out_q_out" : "Y") : "output";
  EXPECT_EQ(node.at("input_names")[0], input_name);
  EXPECT_EQ(node.at("output_names")[0], output_name);
  const auto& input = tensors.at(input_name);
  const auto& alpha = tensors.at(node.at("input_names")[1].get<std::string>());
  const auto& output = tensors.at(output_name);
  EXPECT_EQ(input.at("type"), wrapped ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(output.at("type"), wrapped ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ);
  EXPECT_EQ(alpha.at("type"), QNN_TENSOR_TYPE_STATIC);
  if (wrapped) {
    const auto quant = GetNodeByType("Quantize");
    const auto dequant = GetNodeByType("Dequantize");
    ASSERT_NE(quant, nodes.cend());
    ASSERT_NE(dequant, nodes.cend());
    AssertQnnGraphNode(quant.value(), "Quantize", {"quant_input_defs_0"}, {input_name});
    AssertQnnGraphNode(dequant.value(), "Dequantize", {output_name}, {"qdq_out_dq_out"});
    const auto& graph_input = tensors.at("quant_input_defs_0");
    const auto& graph_output = tensors.at("qdq_out_dq_out");
    EXPECT_EQ(graph_input.at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(graph_output.at("type"), QNN_TENSOR_TYPE_APP_READ);
    AssertQnnGraphTensor(graph_input, spec.shape, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph_output, spec.shape, QNN_DATATYPE_FLOAT_32);
  }
  const auto dtype = quantized ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
  AssertQnnGraphTensor(input, spec.shape, dtype);
  AssertQnnGraphTensor(output, spec.shape, dtype);
  AssertQnnGraphTensor(alpha, {1}, dtype);
  if (quantized) {
    const auto AssertTensorQuantization = [](const nlohmann::json& tensor, const QnnTestQparams& expected) {
      const auto& params = tensor.at("quant_params");
      EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
      EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), expected.scale);
      EXPECT_EQ(params.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point));
    };
    AssertTensorQuantization(input, MakeLeakyReluInputQuantParams(spec));
    AssertTensorQuantization(output, MakeLeakyReluOutputQuantParams(spec));
    AssertTensorQuantization(alpha, {spec.alpha / 255.0f, 0});
  } else {
    EXPECT_EQ(alpha.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
}

}  // namespace onnxruntime::test
