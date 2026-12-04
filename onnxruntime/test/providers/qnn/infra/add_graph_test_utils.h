// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include <QnnTypes.h>
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "test/providers/qnn/infra/add_test_utils.h"

namespace onnxruntime {
namespace test {

inline void AssertAddGraphNode(const nlohmann::json& graph, const char* name, const char* type,
                               const std::vector<std::string>& inputs,
                               const std::vector<std::string>& outputs) {
  SCOPED_TRACE(name);
  const auto& nodes = graph.at("graph").at("nodes");
  ASSERT_TRUE(nodes.contains(name));
  const auto& node = nodes.at(name);
  EXPECT_EQ(node.at("type"), type);
  EXPECT_EQ(node.at("package"), "qti.aisw");
  EXPECT_EQ(node.at("input_names"), inputs);
  EXPECT_EQ(node.at("output_names"), outputs);
}

inline void AssertAddGraphTensor(const nlohmann::json& graph, const char* name,
                                 Qnn_DataType_t dtype, Qnn_TensorType_t role,
                                 const std::vector<int64_t>& dims) {
  SCOPED_TRACE(name);
  const auto& tensors = graph.at("graph").at("tensors");
  ASSERT_TRUE(tensors.contains(name));
  const auto& tensor = tensors.at(name);
  EXPECT_EQ(tensor.at("data_type"), dtype);
  EXPECT_EQ(tensor.at("type"), role);
  EXPECT_EQ(tensor.at("dims"), dims);
}

template <typename QType>
inline void AssertAddGraphQuantization(const nlohmann::json& graph, const char* name,
                                       const QuantParams<QType>& expected) {
  SCOPED_TRACE(name);
  const auto& qp = graph.at("graph").at("tensors").at(name).at("quant_params");
  EXPECT_EQ(qp.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(qp.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(qp.at("scale_offset").at("scale").get<float>(), expected.scale);
  EXPECT_EQ(qp.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point));
}

inline void AssertAddGraphFloatTensor(const nlohmann::json& graph, const char* name,
                                      Qnn_TensorType_t role, const std::vector<int64_t>& dims) {
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, name, QNN_DATATYPE_FLOAT_32, role, dims));
  const auto& qp = graph.at("graph").at("tensors").at(name).at("quant_params");
  EXPECT_EQ(qp.at("definition"), QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(qp.at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
}

inline void AssertAddFP64SessionGraph(const nlohmann::json& graph) {
  const std::vector<int64_t> dims{1, 2, 2, 3};
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 3u);
  ASSERT_EQ(graph.at("graph").at("tensors").size(), 5u);
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "cast1", "Cast", {"input"}, {"cast1_output"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "add", "ElementWiseAdd",
                                             {"cast1_output", "add_const"}, {"add_output"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "cast2", "Cast", {"add_output"}, {"output"}));
  // ONNX double intermediates lower to QNN FLOAT32, including the broadcast constant.
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "input", QNN_TENSOR_TYPE_APP_WRITE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "cast1_output", QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "add_const", QNN_TENSOR_TYPE_STATIC, {3}));
  EXPECT_EQ(graph.at("graph").at("tensors").at("add_const").at("params_count"), "3");
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "add_output", QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "output", QNN_TENSOR_TYPE_APP_READ, dims));
  // JSON omits static payload bytes; the shared model and Accuracy own their values.
}

inline void AssertAddExplicitConvertSessionGraph(const nlohmann::json& graph,
                                                 const QuantParams<uint16_t>& output_qparams) {
  const auto inputs = AddInputDefs(AddScenario::ExplicitConvert);
  const auto dims = inputs[0].GetShape();
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 5u);
  ASSERT_EQ(graph.at("graph").at("tensors").size(), 7u);
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "input0_u8_q", "Quantize", {"input0"}, {"input0_u8_q_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "input0_u8_dq_2", "Convert",
                                             {"input0_u8_q_out"}, {"input0_u16_q_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "input1_u16_q", "Quantize", {"input1"}, {"input1_u16_q_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "Add", "ElementWiseAdd",
                                             {"input0_u16_q_out", "input1_u16_q_out"}, {"qdq_out_q_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "qdq_out_dq", "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "input0", QNN_TENSOR_TYPE_APP_WRITE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "input1", QNN_TENSOR_TYPE_APP_WRITE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "input0_u8_q_out", QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "input0_u8_q_out", GetTestInputQuantParams<uint8_t>(inputs[0])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "input0_u16_q_out", QNN_DATATYPE_UFIXED_POINT_16, QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "input0_u16_q_out", GetTestInputQuantParams<uint16_t>(inputs[0])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "input1_u16_q_out", QNN_DATATYPE_UFIXED_POINT_16, QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "input1_u16_q_out", GetTestInputQuantParams<uint16_t>(inputs[1])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "qdq_out_q_out", QNN_DATATYPE_UFIXED_POINT_16, QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "qdq_out_q_out", output_qparams));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "qdq_out_dq_out", QNN_TENSOR_TYPE_APP_READ, dims));
}

inline void AssertAddStaticBroadcastSessionGraph(const nlohmann::json& graph,
                                                 const QuantParams<uint8_t>& output_qparams) {
  const auto inputs = AddInputDefs(AddScenario::StaticBroadcastU8);
  const auto dims = inputs[0].GetShape();
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 3u);
  ASSERT_EQ(graph.at("graph").at("tensors").size(), 5u);
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "qdq_in0_q", "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "Add_node", "ElementWiseAdd",
                                             {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "qdq_out_dq", "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"}));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "quant_input_defs_0", QNN_TENSOR_TYPE_APP_WRITE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "qdq_in0_q_out", QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "qdq_in0_q_out", GetTestInputQuantParams<uint8_t>(inputs[0])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "qdq_in1_q_out", QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_STATIC, inputs[1].GetShape()));
  EXPECT_EQ(graph.at("graph").at("tensors").at("qdq_in1_q_out").at("params_count"), "2");
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "qdq_in1_q_out", GetTestInputQuantParams<uint8_t>(inputs[1])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "qdq_out_q_out", QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_NATIVE, dims));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "qdq_out_q_out", output_qparams));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphFloatTensor(graph, "qdq_out_dq_out", QNN_TENSOR_TYPE_APP_READ, dims));
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
