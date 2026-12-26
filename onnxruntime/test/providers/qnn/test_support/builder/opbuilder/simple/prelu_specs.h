// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct PReluSpec {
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
inline const std::vector<PReluSpec> kPReluG04Specs = {
    {"BinaryOp_PRelu_DynamicSlopes", {1, 2, 2, 2}, -10.0f, 10.0f, 8, false, {}, "QDQ", false, false, 16, ""},
    {"BinaryOp_PRelu_StaticSlopes", {1, 2, 2, 2}, -10.0f, 10.0f, 8, false, {}, "QDQ", false, false, 16, ""},
};
}  // namespace onnxruntime::test
