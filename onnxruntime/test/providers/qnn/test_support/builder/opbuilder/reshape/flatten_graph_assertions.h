// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

// Used with both a direct builder and an actual session dump. Do not accept
// tensor existence alone: the sole node must connect the declared graph IO.
inline void AssertFlattenReshapeGraph(const nlohmann::json& json,
                                      const std::string& input_name,
                                      const std::string& output_name,
                                      const std::vector<int64_t>& input_shape,
                                      const std::vector<int64_t>& output_shape,
                                      uint32_t dtype,
                                      bool expect_equal_qparams = true) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  AssertQnnGraphNode(nodes.begin().value(), "Reshape", {input_name}, {output_name});
  const auto& input = graph.at("tensors").at(input_name);
  const auto& output = graph.at("tensors").at(output_name);
  AssertQnnGraphTensor(input, input_shape, dtype);
  AssertQnnGraphTensor(output, output_shape, dtype);
  if (expect_equal_qparams) {
    AssertQnnGraphQuantParamsEqual(input, output);
  }
}

}  // namespace test
}  // namespace onnxruntime
