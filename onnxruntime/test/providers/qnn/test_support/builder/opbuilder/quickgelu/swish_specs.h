// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct SwishSpec {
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
inline const std::vector<SwishSpec> kSwishG04Specs = {
    {"UnaryOp_Swish_FP16", {7}, -10.0f, 10.0f, 7, false, {-4.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f}, "Fp16", false, false, 24, ""},
    {"UnaryOp_Swish_QDQ_U8", {7}, -10.0f, 10.0f, 7, false, {-10.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f}, "QDQ", false, false, 24, ""},
    {"UnaryOp_Swish_QDQ_U16", {7}, -10.0f, 10.0f, 7, false, {-10.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f}, "QDQ", true, true, 24, ""},
    {"UnaryOp_Swish_QnnGraph", {7}, -10.0f, 10.0f, 7, false, {-10.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f}, "QDQ", false, false, 24, ""},
};
}  // namespace onnxruntime::test
