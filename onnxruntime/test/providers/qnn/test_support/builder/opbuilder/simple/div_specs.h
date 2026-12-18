// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct DivInputSpec {
  std::vector<int64_t> shape;
  bool initializer;
  bool random;
  float minimum;
  float maximum;
  std::vector<float> values;
};

struct DivSpec {
  const char* name;
  const char* mode;
  std::vector<DivInputSpec> inputs;
  int opset;
  std::vector<int64_t> output_shape;
};

inline const std::vector<DivSpec> kDivSpecs = {
    {"BinaryOp_Div4D_SmallInputs", "u8", {{{1, 2, 2, 2}, false, false, 0.0f, 0.0f, {-10.0f, -8.0f, -1.0f, 0.0f, 1.0f, 2.1f, 8.0f, 10.0f}}, {{1, 2, 2, 2}, false, false, 0.0f, 0.0f, {5.0f, 4.0f, 1.0f, 1.0f, 1.0f, 4.0f, 4.0f, 5.0f}}}, 17, {1, 2, 2, 2}},
    {"BinaryOp_Div4D_U16_SmallInputs", "u16", {{{1, 2, 2, 2}, false, false, 0.0f, 0.0f, {-10.0f, -8.0f, -1.0f, 0.0f, 1.0f, 2.1f, 8.0f, 10.0f}}, {{1, 2, 2, 2}, false, false, 0.0f, 0.0f, {5.0f, 4.0f, 1.0f, 1.0f, 1.0f, 4.0f, 4.0f, 5.0f}}}, 17, {1, 2, 2, 2}},
    {"BinaryOp_Div4D_LargeInputs", "u8", {{{1, 3, 768, 1152}, false, true, -1.0f, 1.0f, {}}, {{1, 3, 768, 1152}, false, true, 1.0f, 2.0f, {}}}, 17, {1, 3, 768, 1152}},
    {"BinaryOp_Div4D_Broadcast", "u8", {{{1, 3, 768, 1152}, false, true, -1.0f, 1.0f, {}}, {{3, 1, 1}, true, false, 0.0f, 0.0f, {1.0f, 0.5f, -0.3f}}}, 17, {1, 3, 768, 1152}},
};

}  // namespace test
}  // namespace onnxruntime
