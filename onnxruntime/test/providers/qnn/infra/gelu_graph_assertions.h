// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime {
namespace test {
namespace gelu_test {

// Inspect every partition. A missing dump must not make a rejection pass.
inline void AssertGeluFusion(const std::vector<nlohmann::json>& graphs, bool fused,
                             const std::vector<int64_t>& shape) {
  ASSERT_FALSE(graphs.empty()) << "No compiled QNN graph was produced";
  size_t gelu_count = 0;
  for (const auto& root : graphs) {
    const auto& graph = root.at("graph");
    ASSERT_TRUE(graph.at("nodes").is_object());
    for (const auto& node : graph.at("nodes")) {
      if (node.at("type") != "Gelu") continue;
      ++gelu_count;
      ASSERT_EQ(node.at("input_names").size(), 1u);
      ASSERT_EQ(node.at("output_names").size(), 1u);
      for (const char* field : {"input_names", "output_names"}) {
        const auto name = node.at(field)[0].get<std::string>();
        ASSERT_TRUE(graph.at("tensors").contains(name));
        EXPECT_EQ(graph.at("tensors").at(name).at("dims"), nlohmann::json(shape));
      }
    }
  }
  EXPECT_EQ(gelu_count, fused ? 1u : 0u);
}

}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
