// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct ReduceProdSpec {
  const char* case_id;
  int opset;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> axes;
  bool keepdims;
};

inline const std::vector<ReduceProdSpec> kReduceProdComponentSpecs{
    {"ReduceProdOpset18_SlightlyInaccurate_WindowsLinuxX64", 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceProdOpset18", 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceProdOpset13", 13, {2, 2}, {1, 1}, {0, 1}, true},
};

}  // namespace onnxruntime::test
