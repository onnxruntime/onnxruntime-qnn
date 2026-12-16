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

inline const std::vector<ReduceMinSpec> kReduceMinComponentSpecs = {
    {"Opset18_Fp32", ReduceMinProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}},
    {"Opset13_Fp32", ReduceMinProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}},
};

inline const std::vector<ReduceMinSpec> kReduceMinHtpSpecs = {
    {"Opset18_QdqU8", ReduceMinProfile::QdqU8, 18, {2, 2}, {1, 1}, {0, 1}},
    {"Opset13_QdqU8", ReduceMinProfile::QdqU8, 13, {2, 2}, {1, 1}, {0, 1}},
    // Exact GetFloatDataInRange(-10, 10, 9) legacy input, including draw-free setup.
    {"Opset18_QdqS8", ReduceMinProfile::QdqS8, 18, {3, 3}, {1, 1}, {0, 1}, true, {-10.0f, -7.5f, -5.0f, -2.5f, 0.0f, 2.5f, 5.0f, 7.5f, 10.0f}},
};

}  // namespace test
}  // namespace onnxruntime
