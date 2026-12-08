// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct LogicalCompareSpec {
  const char* name;
  const char* op_type;
  const char* qnn_op_type;
  std::vector<int64_t> shape;
  float scale;
  uint8_t zero_point;
  int opset;
};

// Stable legacy stems pair direct graph and Accuracy scenarios.
inline const std::vector<LogicalCompareSpec> kLogicalCompareSpecs = {
    {"LogicalOpEqual4D", "Equal", "ElementWiseEqual", {1, 3, 16, 16}, 0.0038f, 127, 17},
    {"LogicalOpGreater4D", "Greater", "ElementWiseGreater", {1, 3, 16, 16}, 0.0038f, 127, 17},
    {"LogicalOpGreaterOrEqual4D", "GreaterOrEqual", "ElementWiseGreaterEqual", {1, 3, 16, 16}, 0.0038f, 127, 17},
    {"LogicalOpLess4D", "Less", "ElementWiseLess", {1, 3, 16, 16}, 0.0038f, 127, 17},
    {"LogicalOpLessOrEqual4D", "LessOrEqual", "ElementWiseLessEqual", {1, 3, 16, 16}, 0.0038f, 127, 17},
};

inline const LogicalCompareSpec kEqualToCastSpec = {
    "EqualToCast4D", "Equal", "ElementWiseEqual", {1, 3, 8, 8}, 0.0038f, 0, 17};

}  // namespace onnxruntime::test
