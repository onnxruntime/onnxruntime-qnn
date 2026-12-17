// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct MulInputSpec {
  std::vector<int64_t> shape;
  bool initializer;
  bool random;
  float minimum;
  float maximum;
  std::vector<float> values;
};

struct MulSpec {
  const char* name;
  const char* mode;
  std::vector<MulInputSpec> inputs;
  int opset;
  std::vector<int64_t> output_shape;
};

inline const std::vector<MulSpec> kMulSpecs = {
    {"BinaryOp_Mul4D", "u8", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}}, 17, {1, 2, 2, 2}},
    {"BinaryOp_Mul4D_U16", "u16", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}}, 17, {1, 2, 2, 2}},
    {"Mul_U8_U16_MixedInputs", "mixed_inputs", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -20.0f, 20.0f, {}}}, 21, {1, 2, 2, 2}},
    {"Mul_U8U8_U16Out_Mixed", "mixed_output", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -5.0f, 5.0f, {}}}, 21, {1, 2, 2, 2}},
};

}  // namespace test
}  // namespace onnxruntime
