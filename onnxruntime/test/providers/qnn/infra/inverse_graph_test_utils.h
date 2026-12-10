// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

namespace onnxruntime {
namespace test {

// Inspect actual emitted edges rather than depending on generated node IDs.
// Framework-owned FP32/BF16 Convert nodes may sit on either boundary.
inline void AssertInverseGraph(const nlohmann::json& graph,
                               const std::vector<int64_t>& shape,
                               const std::string& expected_input = "",
                               const std::string& expected_output = "") {
  using Json = nlohmann::json;
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  std::map<std::string, std::vector<const Json*>> ops;
  std::map<std::string, const Json*> producers;
  for (const auto& node : nodes) {
    const auto type = node.at("type").get<std::string>();
    ASSERT_EQ(node.at("output_names").size(), 1u) << type;
    for (const auto& input : node.at("input_names")) {
      ASSERT_TRUE(tensors.contains(input.get<std::string>())) << input;
    }
    ASSERT_TRUE(tensors.contains(node.at("output_names").at(0).get<std::string>()));
    if (type == QNN_OP_CONVERT) {
      ASSERT_EQ(node.at("input_names").size(), 1u);
      const auto& input = tensors.at(node.at("input_names").at(0).get<std::string>());
      const auto& output = tensors.at(node.at("output_names").at(0).get<std::string>());
      EXPECT_EQ(input.at("dims"), output.at("dims"));
      for (const auto* tensor : {&input, &output}) {
        const auto dtype = tensor->at("data_type").get<uint32_t>();
        EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
        EXPECT_EQ(tensor->at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
      }
    }
    EXPECT_TRUE(type == QNN_OP_RESHAPE || type == QNN_OP_STRIDED_SLICE ||
                type == QNN_OP_ELEMENT_WISE_MULTIPLY || type == QNN_OP_ELEMENT_WISE_SUBTRACT ||
                type == QNN_OP_CONCAT || type == QNN_OP_ELEMENT_WISE_DIVIDE ||
                type == QNN_OP_CONVERT || type == QNN_OP_QUANTIZE || type == QNN_OP_DEQUANTIZE)
        << type;
    ops[node.at("type").get<std::string>()].push_back(&node);
    for (const auto& output : node.at("output_names")) {
      EXPECT_TRUE(producers.emplace(output.get<std::string>(), &node).second);
    }
  }
  ASSERT_EQ(ops[QNN_OP_RESHAPE].size(), 2u);
  ASSERT_EQ(ops[QNN_OP_STRIDED_SLICE].size(), 4u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_MULTIPLY].size(), 3u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_SUBTRACT].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_CONCAT].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_DIVIDE].size(), 1u);

  auto source = [&](std::string name) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      auto p = producers.find(name);
      if (p == producers.end() || p->second->at("type") != QNN_OP_CONVERT) break;
      EXPECT_EQ(p->second->at("input_names").size(), 1u);
      name = p->second->at("input_names").at(0).get<std::string>();
    }
    return name;
  };
  auto output = [](const Json& node) { return node.at("output_names").at(0).get<std::string>(); };
  auto inputs = [&](const Json& node) {
    std::vector<std::string> names;
    for (const auto& input : node.at("input_names")) names.push_back(source(input.get<std::string>()));
    return names;
  };
  const int64_t batches = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<>{}) / 4;
  const std::vector<int64_t> flat_shape{batches, 4};
  const std::vector<int64_t> column_shape{batches, 1};
  auto assert_tensor = [&](const std::string& name, const std::vector<int64_t>& dims) {
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("dims"), Json(dims));
    const auto dtype = tensor.at("data_type").get<uint32_t>();
    EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  };
  std::array<std::string, 4> columns;
  std::array<bool, 4> seen{};
  std::string flattened;
  for (const auto* slice : ops[QNN_OP_STRIDED_SLICE]) {
    ASSERT_EQ(slice->at("input_names").size(), 1u);
    ASSERT_EQ(slice->at("output_names").size(), 1u);
    const auto& ranges = slice->at("tensor_params").at(QNN_OP_STRIDED_SLICE_PARAM_RANGES);
    ASSERT_EQ(ranges.size(), 1u);
    const auto& range = ranges.begin().value();
    EXPECT_EQ(range.at("dims"), (Json{2, 3}));
    const auto& data = range.at("data");
    ASSERT_EQ(data.size(), 2u);
    const auto column = data.at(1).at(0).get<size_t>();
    ASSERT_LT(column, columns.size());
    EXPECT_FALSE(seen[column]);
    seen[column] = true;
    EXPECT_EQ(data, (Json{{0, 0, 1}, {column, column + 1, 1}}));
    for (const auto* mask : {QNN_OP_STRIDED_SLICE_PARAM_BEGIN_MASK, QNN_OP_STRIDED_SLICE_PARAM_END_MASK}) {
      const auto& scalar = slice->at("scalar_params").at(mask);
      EXPECT_EQ(scalar, (Json{{std::to_string(QNN_DATATYPE_UINT_32), 1}}));
    }
    const auto input = inputs(*slice).at(0);
    if (flattened.empty()) flattened = input;
    EXPECT_EQ(input, flattened);
    columns[column] = output(*slice);
    assert_tensor(columns[column], column_shape);
  }
  ASSERT_NE(producers.find(flattened), producers.end());
  EXPECT_EQ(producers.at(flattened)->at("type"), QNN_OP_RESHAPE);
  assert_tensor(flattened, flat_shape);
  const auto& input_reshape = *producers.at(flattened);
  ASSERT_EQ(input_reshape.at("input_names").size(), 1u);
  assert_tensor(input_reshape.at("input_names").at(0).get<std::string>(), shape);
  if (!expected_input.empty()) {
    EXPECT_EQ(inputs(input_reshape).at(0), expected_input);
  }

  const auto& determinant = *ops[QNN_OP_ELEMENT_WISE_SUBTRACT].at(0);
  const auto det_inputs = inputs(determinant);
  ASSERT_EQ(det_inputs.size(), 2u);
  for (size_t i = 0; i < det_inputs.size(); ++i) {
    ASSERT_NE(producers.find(det_inputs[i]), producers.end());
    const auto& product = *producers.at(det_inputs[i]);
    EXPECT_EQ(product.at("type"), QNN_OP_ELEMENT_WISE_MULTIPLY);
    EXPECT_EQ(inputs(product), (i == 0 ? std::vector<std::string>{columns[0], columns[3]}
                                       : std::vector<std::string>{columns[1], columns[2]}));
    assert_tensor(output(product), column_shape);
  }
  assert_tensor(output(determinant), column_shape);

  const auto& concat = *ops[QNN_OP_CONCAT].at(0);
  EXPECT_EQ(inputs(concat), (std::vector<std::string>{columns[3], columns[1], columns[2], columns[0]}));
  EXPECT_EQ(concat.at("scalar_params").at(QNN_OP_CONCAT_PARAM_AXIS),
            (Json{{std::to_string(QNN_DATATYPE_UINT_32), 1}}));
  assert_tensor(output(concat), flat_shape);
  const auto& divide = *ops[QNN_OP_ELEMENT_WISE_DIVIDE].at(0);
  const auto div_inputs = inputs(divide);
  ASSERT_EQ(div_inputs.size(), 2u);
  EXPECT_EQ(div_inputs[1], output(determinant));
  ASSERT_NE(producers.find(div_inputs[0]), producers.end());
  const auto& adjugate = *producers.at(div_inputs[0]);
  EXPECT_EQ(adjugate.at("type"), QNN_OP_ELEMENT_WISE_MULTIPLY);
  const auto adj_inputs = inputs(adjugate);
  ASSERT_EQ(adj_inputs.size(), 2u);
  EXPECT_EQ(adj_inputs[0], output(concat));
  assert_tensor(adj_inputs[1], {4});
  EXPECT_EQ(tensors.at(adj_inputs[1]).at("type"), QNN_TENSOR_TYPE_STATIC);
  assert_tensor(output(adjugate), flat_shape);
  assert_tensor(output(divide), flat_shape);

  const Json* output_reshape = nullptr;
  for (const auto* reshape : ops[QNN_OP_RESHAPE]) {
    if (inputs(*reshape) == std::vector<std::string>{output(divide)}) output_reshape = reshape;
  }
  ASSERT_NE(output_reshape, nullptr);
  ASSERT_EQ(output_reshape->at("output_names").size(), 1u);
  assert_tensor(output(*output_reshape), shape);
  if (!expected_output.empty()) {
    EXPECT_EQ(source(expected_output), output(*output_reshape));
  }
}

}  // namespace test
}  // namespace onnxruntime
