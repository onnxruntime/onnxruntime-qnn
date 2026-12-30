// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "QnnTypes.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime {
namespace test {

inline void AssertQnnGraphNode(const nlohmann::json& node, const std::string& type,
                               const std::vector<std::string>& input_names,
                               const std::vector<std::string>& output_names) {
  EXPECT_EQ(node.at("type"), type);
  EXPECT_EQ(node.at("input_names"), nlohmann::json(input_names));
  EXPECT_EQ(node.at("output_names"), nlohmann::json(output_names));
}

inline void AssertQnnGraphTensor(const nlohmann::json& tensor,
                                 const std::vector<int64_t>& shape, uint32_t dtype) {
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  EXPECT_EQ(tensor.at("data_type"), dtype);
}

inline void AssertQnnGraphQuantParamsEqual(const nlohmann::json& lhs, const nlohmann::json& rhs) {
  EXPECT_EQ(lhs.at("quant_params"), rhs.at("quant_params"));
}

// Inspect the real compiled graph. Expected op types come from independent SDK
// constants in the calling op's spec; parameters come from its actual model.
inline void AssertQnnUnaryGraph(const nlohmann::json& json, const std::string& op_type,
                                const std::vector<int64_t>& shape, uint32_t dtype,
                                float input_scale, int32_t input_offset,
                                float output_scale, int32_t output_offset) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* unary = nullptr;
  size_t count = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == op_type) {
      unary = &node;
      ++count;
    }
  }
  ASSERT_EQ(count, 1u);
  ASSERT_NE(unary, nullptr);
  ASSERT_EQ(unary->at("input_names").size(), 1u);
  ASSERT_EQ(unary->at("output_names").size(), 1u);
  const auto input = unary->at("input_names")[0].get<std::string>();
  const auto output = unary->at("output_names")[0].get<std::string>();
  ASSERT_NE(input, output);
  const nlohmann::json* producer = nullptr;
  const nlohmann::json* consumer = nullptr;
  size_t producers = 0;
  size_t consumers = 0;
  for (const auto& node : nodes) {
    if (node.at("output_names").size() == 1u && node.at("output_names")[0] == input) {
      producer = &node;
      ++producers;
    }
    if (node.at("input_names").size() == 1u && node.at("input_names")[0] == output) {
      consumer = &node;
      ++consumers;
    }
  }
  ASSERT_EQ(producers, 1u);
  ASSERT_EQ(consumers, 1u);
  ASSERT_NE(producer, nullptr);
  ASSERT_NE(consumer, nullptr);
  ASSERT_EQ(producer->at("input_names").size(), 1u);
  ASSERT_EQ(consumer->at("output_names").size(), 1u);
  const auto graph_input = producer->at("input_names")[0].get<std::string>();
  const auto graph_output = consumer->at("output_names")[0].get<std::string>();
  ASSERT_NE(graph_input, graph_output);
  ASSERT_NE(graph_input, input);
  ASSERT_NE(graph_input, output);
  ASSERT_NE(graph_output, input);
  ASSERT_NE(graph_output, output);
  AssertQnnGraphNode(*producer, "Quantize", {graph_input}, {input});
  AssertQnnGraphNode(*unary, op_type, {input}, {output});
  AssertQnnGraphNode(*consumer, "Dequantize", {output}, {graph_output});
  AssertQnnGraphTensor(tensors.at(graph_input), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(graph_output), shape, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at(graph_input).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at(graph_output).at("type"), QNN_TENSOR_TYPE_APP_READ);
  const auto assert_params = [&](const std::string& name, float scale, int32_t offset) {
    const auto& tensor = tensors.at(name);
    AssertQnnGraphTensor(tensor, shape, dtype);
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scale);
    EXPECT_EQ(params.at("scale_offset").at("offset").get<int32_t>(), offset);
  };
  assert_params(input, input_scale, input_offset);
  assert_params(output, output_scale, output_offset);
}

}  // namespace test
}  // namespace onnxruntime
