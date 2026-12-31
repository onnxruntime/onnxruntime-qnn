// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "QnnTypes.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

template <typename Spec>
void AssertBooleanGraph(const nlohmann::json& graph, const Spec& spec, const std::string& qnn_op) {
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  std::vector<std::string> inputs;
  for (size_t i = 0; i < spec.input_shapes.size(); ++i) inputs.push_back("input_defs_1_" + std::to_string(i));
  AssertQnnGraphNode(nodes.begin().value(), qnn_op, inputs, {"Y"});
  const auto& tensors = graph.at("tensors");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = tensors.at(inputs[i]);
    AssertQnnGraphTensor(tensor, spec.input_shapes[i], static_cast<uint32_t>(QNN_DATATYPE_BOOL_8));
    EXPECT_EQ(tensor.at("type"), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_WRITE));
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
  const auto& output = tensors.at("Y");
  AssertQnnGraphTensor(output, spec.output_shape, static_cast<uint32_t>(QNN_DATATYPE_BOOL_8));
  EXPECT_EQ(output.at("type"), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_READ));
  EXPECT_EQ(output.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
}

}  // namespace onnxruntime::test
