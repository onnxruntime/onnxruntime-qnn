// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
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

inline void AssertQnnTensorScaleOffset(const nlohmann::json& tensor, float scale, int32_t offset) {
  const auto& quant = tensor.at("quant_params");
  EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), offset);
}

inline void AssertQnnReduceNode(const nlohmann::json& graph, const char* op_type,
                                const std::string& node_name, const std::string& input_name,
                                const std::string& output_name, const std::vector<int64_t>& input_shape,
                                const std::vector<int64_t>& output_shape, std::vector<int64_t> axes,
                                uint32_t dtype, bool keepdims) {
  const auto& node = graph.at("nodes").at(node_name);
  AssertQnnGraphNode(node, op_type, {input_name}, {output_name});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at(input_name), input_shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), output_shape, dtype);
  if (axes.empty()) {
    axes.resize(input_shape.size());
    std::iota(axes.begin(), axes.end(), int64_t{0});
  } else {
    for (auto& axis : axes) {
      if (axis < 0) axis += static_cast<int64_t>(input_shape.size());
    }
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
  }
  const auto& axes_params = node.at("tensor_params").at("axes");
  ASSERT_EQ(axes_params.size(), 1u);
  const auto& axes_param = axes_params.begin().value();
  EXPECT_EQ(axes_param.at("data"), nlohmann::json(axes));
  EXPECT_EQ(axes_param.at("dims"), nlohmann::json(std::vector<int64_t>{static_cast<int64_t>(axes.size())}));
  EXPECT_EQ(axes_param.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at("1288"), keepdims ? 1 : 0);
}

inline void AssertQnnReduceGraph(const nlohmann::json& json, const char* op_type,
                                 const std::vector<int64_t>& input_shape,
                                 const std::vector<int64_t>& output_shape,
                                 const std::vector<int64_t>& axes, uint32_t dtype, bool keepdims) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  AssertQnnReduceNode(graph, op_type, nodes.begin().key(), "input", "output",
                      input_shape, output_shape, axes, dtype, keepdims);
}

}  // namespace test
}  // namespace onnxruntime
