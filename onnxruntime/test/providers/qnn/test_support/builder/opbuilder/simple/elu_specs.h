// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct EluSpec {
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
inline const std::vector<EluSpec> kEluG04Specs = {
    {"UnaryOp_Elu", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, 11, ""},
    {"UnaryOp_Elu_U16", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", true, true, 11, ""},
    {"DedicatedOpType_Elu", {1, 2, 2, 2}, -1.0f, 1.0f, 8, true, {}, "QDQ", false, false, 13, ""},
};
}  // namespace onnxruntime::test
