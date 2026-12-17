// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct SubInputSpec {
  std::vector<int64_t> shape;
  bool initializer;
  bool random;
  float minimum;
  float maximum;
  std::vector<float> values;
};

struct SubSpec {
  const char* name;
  const char* mode;
  std::vector<SubInputSpec> inputs;
  int opset;
  std::vector<int64_t> output_shape;
};

inline const std::vector<SubSpec> kSubSpecs = {
    {"BinaryOp_Sub4D", "u8", {{{1, 3, 8, 8}, false, true, -10.0f, 10.0f, {}}, {{1, 3, 8, 8}, false, true, -10.0f, 10.0f, {}}}, 17, {1, 3, 8, 8}},
    {"BinaryOp_Sub4D_U16", "u16", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, 0.0f, 20.0f, {}}}, 17, {1, 2, 2, 2}},
    {"BinaryOp_Sub4D_LargeInputs", "u8", {{{1, 3, 768, 1152}, false, true, -1.0f, 1.0f, {}}, {{1, 3, 768, 1152}, false, true, -1.0f, 1.0f, {}}}, 17, {1, 3, 768, 1152}},
    {"BinaryOp_Sub4D_Broadcast", "u8", {{{1, 3, 768, 1152}, false, true, -1.0f, 1.0f, {}}, {{3, 1, 1}, true, false, 0.0f, 0.0f, {1.0f, 0.5f, -0.3f}}}, 17, {1, 3, 768, 1152}},
};

}  // namespace test
}  // namespace onnxruntime
