// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

enum class ReduceMinProfile { Float,
                              QdqU8,
                              QdqS8 };

struct ReduceMinSpec {
  const char* name;
  ReduceMinProfile profile;
  int opset;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> axes;
  bool keepdims = true;
  std::vector<float> data{};  // Empty means the legacy builder's random [-10, 10] input.
};

}  // namespace test
}  // namespace onnxruntime
