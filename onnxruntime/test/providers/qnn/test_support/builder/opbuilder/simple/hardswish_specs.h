// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct HardSwishSpec {
  const char* name;
  std::vector<int64_t> shape;
  float minimum;
  float maximum;
  size_t count;
  bool random;
  std::vector<float> values;
  const char* mode;
  bool u16;
  bool contrib_qdq;
  int opset;
  const char* domain;
};
inline const std::vector<HardSwishSpec> kHardSwishG04Specs = {
    {"UnaryOp_HardSwish_FP32", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "Fp32", false, false, 14, ""},
    {"UnaryOp_HardSwish", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, 14, ""},
    {"UnaryOp_HardSwish_U16", {1, 2, 3}, -10.0f, 10.0f, 6, false, {-10.0f, -8.4f, 0.0f, 4.3f, 7.1f, 10.0f}, "QDQ", true, true, 14, ""},
};
}  // namespace onnxruntime::test
