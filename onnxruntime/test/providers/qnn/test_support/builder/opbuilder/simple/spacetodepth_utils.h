// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/spacetodepth_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline TestInputDef<float> MakeSpaceToDepthInput(const SpaceToDepthSpec& spec) {
  return {spec.input_nchw, false, kSpaceToDepthInputValues};
}

inline void AssertSpaceToDepthGraph(const nlohmann::json& json, const SpaceToDepthSpec& spec,
                                    uint32_t dtype, bool direct, float input_scale = 0.f, int32_t input_offset = 0,
                                    float output_scale = 0.f, int32_t output_offset = 0) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto is_space_to_depth = [](const auto& node) {
    return node.at("type") == QNN_OP_SPACE_TO_DEPTH;
  };
  const auto shuffle = std::find_if(nodes.begin(), nodes.end(), is_space_to_depth);
  ASSERT_NE(shuffle, nodes.end());
  ASSERT_EQ(std::count_if(nodes.begin(), nodes.end(), is_space_to_depth), 1);
  const auto inputs = shuffle->at("input_names").get<std::vector<std::string>>();
  const auto outputs = shuffle->at("output_names").get<std::vector<std::string>>();
  ASSERT_EQ(inputs.size(), 1u);
  ASSERT_EQ(outputs.size(), 1u);
  if (direct) {
    EXPECT_EQ(inputs.front(), "input");
    EXPECT_EQ(outputs.front(), "output");
  }
  AssertQnnGraphTensor(tensors.at(inputs.front()), spec.input_nhwc, dtype);
  AssertQnnGraphTensor(tensors.at(outputs.front()), spec.output_nhwc, dtype);

  const auto& block_sizes = shuffle->at("tensor_params").at(QNN_OP_SPACE_TO_DEPTH_PARAM_BLOCK_SIZE);
  ASSERT_EQ(block_sizes.size(), 1u);
  const auto& block = *block_sizes.begin();
  AssertQnnGraphTensor(block, {2}, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(block.at("data"), (std::vector<int64_t>{spec.block_size, spec.block_size}));
  const auto& mode = shuffle->at("scalar_params").at(QNN_OP_SPACE_TO_DEPTH_PARAM_MODE);
  EXPECT_EQ(mode.at(std::to_string(QNN_DATATYPE_UINT_32)), QNN_OP_SPACE_TO_DEPTH_MODE_DCR);
  if (dtype != QNN_DATATYPE_FLOAT_32) {
    AssertQnnGraphScaleOffset(tensors.at(inputs.front()), input_scale, input_offset);
    AssertQnnGraphScaleOffset(tensors.at(outputs.front()), output_scale, output_offset);
  }
}

}  // namespace onnxruntime::test
