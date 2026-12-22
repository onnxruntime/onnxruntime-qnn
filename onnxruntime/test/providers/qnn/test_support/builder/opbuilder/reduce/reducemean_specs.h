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

}  // namespace test
}  // namespace onnxruntime
