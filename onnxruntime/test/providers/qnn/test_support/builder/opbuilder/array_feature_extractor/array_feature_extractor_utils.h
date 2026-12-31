// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "QnnTypes.h"
#include "test/providers/qnn/test_support/builder/opbuilder/array_feature_extractor/array_feature_extractor_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

// The direct builder and the Accuracy fallback must defend the same topology.
// Internal names come from the production builder, not a prescribed name suffix.
inline void AssertArrayFeatureExtractorGraph(const nlohmann::json& json,
                                             const ArrayFeatureExtractorSpec& spec,
                                             const std::string& input_name,
                                             const std::string& indices_name,
                                             const std::string& output_name) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* gather = nullptr;
  size_t gather_count = 0;
  size_t cast_count = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == "Gather") {
      gather = &node;
      ++gather_count;
    } else {
      EXPECT_EQ(node.at("type"), "Cast");
      ++cast_count;
    }
  }
  ASSERT_EQ(gather_count, 1u);
  ASSERT_NE(gather, nullptr);
  ASSERT_EQ(gather->at("input_names").size(), 2u);
  ASSERT_EQ(gather->at("output_names").size(), 1u);
  EXPECT_EQ(gather->at("scalar_params").at("axis").at("50"), spec.input_shape.size() - 1);
  const auto gather_input = gather->at("input_names").at(0).get<std::string>();
  const auto gather_indices = gather->at("input_names").at(1).get<std::string>();
  const auto gather_output = gather->at("output_names").at(0).get<std::string>();
  const bool int64_data = spec.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const bool float_data = spec.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const Qnn_DataType_t data_type = int64_data ? QNN_DATATYPE_INT_64
                                              : (float_data ? QNN_DATATYPE_FLOAT_32 : QNN_DATATYPE_INT_32);
  AssertQnnGraphTensor(tensors.at(input_name), spec.input_shape, data_type);
  AssertQnnGraphTensor(tensors.at(output_name), spec.output_shape, data_type);
  EXPECT_EQ(tensors.at(input_name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at(output_name).at("type"), QNN_TENSOR_TYPE_APP_READ);
  AssertQnnGraphTensor(tensors.at(gather_indices), spec.indices_shape, QNN_DATATYPE_INT_32);

  const auto AssertArrayFeatureExtractorCast = [&](const std::string& from, const std::string& to) {
    size_t found = 0;
    for (const auto& node : nodes) {
      if (node.at("type") == "Cast" && node.at("input_names") == nlohmann::json::array({from}) &&
          node.at("output_names") == nlohmann::json::array({to})) {
        ++found;
      }
    }
    EXPECT_EQ(found, 1u) << "Missing unique Cast from " << from << " to " << to;
  };

  const Qnn_DataType_t gather_type = int64_data ? QNN_DATATYPE_INT_32 : data_type;
  AssertQnnGraphTensor(tensors.at(gather_input), spec.input_shape, gather_type);
  AssertQnnGraphTensor(tensors.at(gather_output), spec.output_shape, gather_type);
  if (int64_data) {
    AssertArrayFeatureExtractorCast(input_name, gather_input);
    AssertArrayFeatureExtractorCast(gather_output, output_name);
    EXPECT_EQ(tensors.at(gather_input).at("type"), QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(tensors.at(gather_output).at("type"), QNN_TENSOR_TYPE_NATIVE);
  } else {
    EXPECT_EQ(gather_input, input_name);
    EXPECT_EQ(gather_output, output_name);
  }
  if (spec.static_indices) {
    EXPECT_EQ(gather_indices, indices_name);
    EXPECT_EQ(tensors.at(indices_name).at("type"), QNN_TENSOR_TYPE_STATIC);
  } else {
    AssertQnnGraphTensor(tensors.at(indices_name), spec.indices_shape, QNN_DATATYPE_INT_64);
    EXPECT_EQ(tensors.at(indices_name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at(gather_indices).at("type"), QNN_TENSOR_TYPE_NATIVE);
    AssertArrayFeatureExtractorCast(indices_name, gather_indices);
  }
  EXPECT_EQ(cast_count, (int64_data ? 2u : 0u) + (spec.static_indices ? 0u : 1u));
}

}  // namespace test
}  // namespace onnxruntime
