// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct AddInputSpec {
  std::vector<int64_t> shape;
  bool initializer;
  bool random;
  float minimum;
  float maximum;
  std::vector<float> values;
};

struct AddSpec {
  const char* name;
  const char* mode;
  std::vector<AddInputSpec> inputs;
  int opset;
  std::vector<int64_t> output_shape;
};

inline const std::vector<AddSpec> kAddSpecs = {
    {"BinaryOp_Add4D", "u8", {{{1, 2, 2, 2}, false, true, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, true, -10.0f, 10.0f, {}}}, 17, {1, 2, 2, 2}},
    {"BinaryOp_Add4D_U16", "u16", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}}, 17, {1, 2, 2, 2}},
    {"BinaryOp_Add4D_FP64", "fp64", {{{1, 2, 2, 3}, false, true, -1.0f, 1.0f, {}}}, 17, {1, 2, 2, 3}},
    {"Add_U8_U16_Convert", "convert_u16", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -20.0f, 20.0f, {}}}, 18, {1, 2, 2, 2}},
    {"Add_U8_S8_SameWidthSignednessMixed", "mixed_signed", {{{1, 2, 2, 2}, false, false, -10.0f, 10.0f, {}}, {{1, 2, 2, 2}, false, false, -20.0f, 20.0f, {}}}, 21, {1, 2, 2, 2}},
};

}  // namespace test
}  // namespace onnxruntime
