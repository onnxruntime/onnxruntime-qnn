// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct SoftplusSpec {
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
inline const std::vector<SoftplusSpec> kSoftplusG04Specs = {
    {"UnaryOp_Softplus_U8", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, 14, ""},
    {"UnaryOp_Softplus_U16", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", true, true, 14, ""},
    {"NeuronOpType_Softplus", {1, 2, 2, 2}, -1.0f, 1.0f, 8, true, {}, "QDQ", false, false, 14, ""},
};
}  // namespace onnxruntime::test
