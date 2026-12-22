// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct SigmoidSpec {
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
inline const std::vector<SigmoidSpec> kSigmoidG04Specs = {
    {"UnaryOp_Sigmoid", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, 13, ""},
    {"UnaryOp_Sigmoid_U16", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", true, true, 13, ""},
    {"DedicatedOpType_Sigmoid", {1, 2, 2, 2}, -1.0f, 1.0f, 8, true, {}, "QDQ", false, false, 13, ""},
    {"Sigmoid_U16In_U8Out_Mixed", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", true, true, 21, ""},
};
}  // namespace onnxruntime::test
