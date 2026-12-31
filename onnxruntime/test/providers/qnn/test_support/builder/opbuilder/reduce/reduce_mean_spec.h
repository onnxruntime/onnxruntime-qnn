// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

struct ReduceMeanSpec {
  const char* name;
  int opset;
  std::vector<int64_t> shape;
  std::vector<int64_t> axes;
  std::vector<int64_t> output_shape;
  std::vector<float> data;
  bool keepdims = true;
  bool signed_qdq = false;
  bool tie_rounding_tolerance = false;
};

// The first four entries preserve the four HTP legacy ReduceMean scenarios.
// Keep literal data and GetFloatDataInRange's iterative rounding unchanged.
inline const std::vector<ReduceMeanSpec> kReduceMeanSpecs = {
    {"ReduceMeanU8Opset18", 18, {2, 2}, {0, 1}, {1, 1}, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true, false, true},
    {"ReduceMeanU8Opset18_LastAxis", 18, {2, 2}, {1}, {2, 1}, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceMeanU8Opset13", 13, {2, 2}, {0, 1}, {1, 1}, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true, false, true},
    {"ReduceMeanS8Opset18", 18, {1, 3, 4, 4}, {0, 1, 2, 3}, {1, 1, 1, 1}, GetFloatDataInRange(-10.0f, 20.0f, 48), true, true},
    {"NegativeAxis", 18, {2, 2}, {-1}, {2, 1}, {2.0f, 4.0f, 6.0f, 8.0f}},
    {"NoKeepDims", 18, {2, 2}, {1}, {2}, {2.0f, 4.0f, 6.0f, 8.0f}, false},
};

}  // namespace test
}  // namespace onnxruntime
