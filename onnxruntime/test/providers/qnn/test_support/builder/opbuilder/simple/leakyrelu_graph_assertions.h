// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>

#include "QnnTypes.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

// Check the same translation contract in direct snapshots and session dumps.
inline void AssertLeakyReluGraph(const nlohmann::json& json, const LeakyReluSpec& spec,
                                 bool full_session = false) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const bool quantized = spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const bool wrapped = full_session && quantized;
  ASSERT_EQ(nodes.size(), wrapped ? 3u : 1u);
  const auto find_node = [&](const char* type) {
    return std::find_if(nodes.cbegin(), nodes.cend(), [&](const auto& node) {
      return node.at("type") == type;
    });
  };
  const auto node_it = find_node("Prelu");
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
    const auto quant = find_node("Quantize");
    const auto dequant = find_node("Dequantize");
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
    const auto check_quant = [](const nlohmann::json& tensor, const QnnTestQparams& expected) {
      const auto& params = tensor.at("quant_params");
      EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
      EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), expected.scale);
      EXPECT_EQ(params.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point));
    };
    check_quant(input, GetLeakyReluInputQparams(spec));
    check_quant(output, GetLeakyReluOutputQparams(spec));
    check_quant(alpha, {spec.alpha / 255.0f, 0});
  } else {
    EXPECT_EQ(alpha.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
}

}  // namespace onnxruntime::test
