// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct TanhSpec {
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
inline const std::vector<TanhSpec> kTanhG04Specs = {
    {"UnaryOp_Tanh", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, 13, ""},
    {"UnaryOp_Tanh_U16", {1, 2, 64}, -10.0f, 10.0f, 128, false, {}, "QDQ", true, true, 13, ""},
    {"DedicatedOpType_Tanh", {1, 2, 2, 2}, -1.0f, 1.0f, 8, true, {}, "QDQ", false, false, 13, ""},
};
}  // namespace onnxruntime::test
