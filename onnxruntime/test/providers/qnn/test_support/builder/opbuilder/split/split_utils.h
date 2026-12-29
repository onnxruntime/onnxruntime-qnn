// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/split/split_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline size_t MakeSplitOutputCount(const SplitSpec& spec) {
  return spec.num_outputs > 0 ? static_cast<size_t>(spec.num_outputs) : spec.split.size();
}

template <typename T>
std::vector<T> MakeSplitInputData(const SplitSpec& spec) {
  size_t count = 1;
  for (int64_t dim : spec.shape) count *= static_cast<size_t>(dim);
  std::vector<T> values(count);
  for (size_t i = 0; i < count; ++i) values[i] = static_cast<T>(i + spec.input_start);
  return values;
}

inline std::vector<std::vector<int64_t>> MakeSplitOutputShapes(const SplitSpec& spec) {
  const auto count = MakeSplitOutputCount(spec);
  const auto axis = static_cast<size_t>(spec.axis < 0 ? spec.axis + spec.shape.size() : spec.axis);
  std::vector<std::vector<int64_t>> shapes(count, spec.shape);
  if (!spec.split.empty()) {
    for (size_t i = 0; i < count; ++i) shapes[i][axis] = spec.split[i];
  } else {
    const int64_t step = (spec.shape[axis] + static_cast<int64_t>(count) - 1) / static_cast<int64_t>(count);
    int64_t remaining = spec.shape[axis];
    for (auto& shape : shapes) {
      shape[axis] = std::min(step, remaining);
      remaining -= shape[axis];
    }
  }
  return shapes;
}

inline Qnn_DataType_t SplitOpDataType(const SplitSpec& spec) {
  switch (spec.quant_type) {
    case SplitQuantType::None:
      return QNN_DATATYPE_INT_32;
    case SplitQuantType::UInt8:
      return QNN_DATATYPE_UFIXED_POINT_8;
    case SplitQuantType::UInt16:
      return QNN_DATATYPE_UFIXED_POINT_16;
  }
  return QNN_DATATYPE_UNDEFINED;
}

inline void AssertSplitGraph(const nlohmann::json& json, const SplitSpec& spec, Qnn_DataType_t boundary_dtype) {
  const auto output_shapes = MakeSplitOutputShapes(spec);
  const std::string type = output_shapes.size() == 1 ? "Reshape" : "Split";
  const auto& graph = json.at("graph");
  const nlohmann::json* split = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == type) {
      ASSERT_EQ(split, nullptr);
      split = &node;
    }
  }
  ASSERT_NE(split, nullptr);
  ASSERT_EQ(split->at("input_names").size(), 1u);
  ASSERT_EQ(split->at("output_names").size(), output_shapes.size());
  const auto input_name = split->at("input_names")[0].get<std::string>();
  const auto dtype = SplitOpDataType(spec);
  const auto& input = graph.at("tensors").at(input_name);
  AssertQnnGraphTensor(input, spec.shape, dtype);
  if (spec.quant_type != SplitQuantType::None) {
    const TestInputDef<float> input_def(spec.shape, false, MakeSplitInputData<float>(spec));
    if (spec.quant_type == SplitQuantType::UInt8) {
      const auto qparams = GetTestInputQuantParams<uint8_t>(input_def);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(input, qparams.scale, -static_cast<int32_t>(qparams.zero_point)));
    } else {
      const auto qparams = GetTestInputQuantParams<uint16_t>(input_def);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(input, qparams.scale, -static_cast<int32_t>(qparams.zero_point)));
    }
  }
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_name, true, spec.shape, boundary_dtype));
  std::set<std::string> outputs;
  for (size_t i = 0; i < output_shapes.size(); ++i) {
    const auto name = split->at("output_names")[i].get<std::string>();
    EXPECT_TRUE(outputs.insert(name).second);
    EXPECT_NE(name, input_name);
    const auto& tensor = graph.at("tensors").at(name);
    AssertQnnGraphTensor(tensor, output_shapes[i], dtype);
    AssertQnnGraphQuantParamsEqual(input, tensor);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, name, false, output_shapes[i], boundary_dtype));
  }
  if (output_shapes.size() == 1) {
    EXPECT_TRUE(split->at("scalar_params").empty());
    EXPECT_TRUE(split->at("tensor_params").empty());
  } else {
    const auto axis = static_cast<size_t>(spec.axis < 0 ? spec.axis + spec.shape.size() : spec.axis);
    EXPECT_EQ(split->at("scalar_params").at("axis").at(std::to_string(QNN_DATATYPE_UINT_32)), axis);
    std::vector<int64_t> indices;
    int64_t end = 0;
    for (size_t i = 0; i + 1 < output_shapes.size(); ++i) {
      end += output_shapes[i][axis];
      indices.push_back(end);
    }
    const auto& parameters = split->at("tensor_params").at("split_index");
    ASSERT_EQ(parameters.size(), 1u);
    const auto parameter = parameters.begin().value();
    AssertQnnGraphTensor(parameter, {static_cast<int64_t>(indices.size())}, QNN_DATATYPE_UINT_32);
    EXPECT_EQ(parameter.at("type"), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(parameter.at("data"), nlohmann::json(indices));
  }
}

}  // namespace onnxruntime::test
