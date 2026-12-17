// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct PowInputSpec {
  std::vector<int64_t> shape;
  bool initializer;
  bool random;
  float minimum;
  float maximum;
  std::vector<float> values;
};

struct PowSpec {
  const char* name;
  const char* mode;
  std::vector<PowInputSpec> inputs;
  int opset;
  std::vector<int64_t> output_shape;
};

inline const std::vector<PowSpec> kPowSpecs = {
    {"BinaryOp_Pow", "u8", {{{1, 2, 2, 2}, false, false, 0.0f, 0.0f, {-10.0f, -8.0f, -6.0f, 1.0f, 2.0f, 3.0f, 5.5f, 10.0f}}, {{1, 2, 2, 2}, false, false, 0.0f, 0.0f, {-2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f, 1.5f, 0.2f}}}, 15, {1, 2, 2, 2}},
};

}  // namespace test
}  // namespace onnxruntime
