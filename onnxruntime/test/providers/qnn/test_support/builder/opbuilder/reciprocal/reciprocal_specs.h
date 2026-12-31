// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct ReciprocalInputSpec {
  std::vector<int64_t> shape;
  bool initializer;
  bool random;
  float minimum;
  float maximum;
  std::vector<float> values;
};

struct ReciprocalSpec {
  const char* name;
  const char* mode;
  std::vector<ReciprocalInputSpec> inputs;
  int opset;
  std::vector<int64_t> output_shape;
};

inline const std::vector<ReciprocalSpec> kReciprocalSpecs = {
    {"Reciprocal_Basic_FLOAT", "float32", {{{2, 2}, false, false, 0.0f, 0.0f, {1.0f, 2.0f, 0.5f, 4.0f}}}, 13, {2, 2}},
    {"Reciprocal_Basic_FP16", "float16", {{{2, 2}, false, false, 0.0f, 0.0f, {1.0f, 2.0f, 0.5f, 4.0f}}}, 13, {2, 2}},
    {"Reciprocal_QU8", "u8", {{{2, 2}, false, false, 1.0f, 5.0f, {}}}, 13, {2, 2}},
};

}  // namespace test
}  // namespace onnxruntime
