// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct HardSigmoidSpec {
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
  bool custom_attributes;
  int opset;
  const char* domain;
};
inline const std::vector<HardSigmoidSpec> kHardSigmoidG04Specs = {
    {"UnaryOp_HardSigmoid_QU8", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, true, 21, ""},
    {"UnaryOp_HardSigmoid_QU16", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", true, false, false, 21, ""},
    {"HardSigmoidMul_QU16_ScaleOverride", {1, 16, 1, 1}, -3.0f, 3.0f, 16, false, {}, "QDQ", true, true, false, 21, ""},
    {"UnaryOp_HardSigmoid_QDQ_Supported", {1, 2, 2, 2}, -10.0f, 10.0f, 8, true, {}, "QDQ", false, false, false, 19, ""},
    {"UnaryOp_HardSigmoid_FP32_as_FP16_Rank3Defaults", {1, 2, 8}, -5.0f, 5.0f, 16, false, {}, "Fp32", false, false, false, 21, ""},
    {"UnaryOp_HardSigmoid_FP32_as_FP16_Rank4CustomAttrs", {1, 2, 2, 4}, -5.0f, 5.0f, 16, false, {}, "Fp32", false, false, true, 21, ""},
    {"UnaryOp_HardSigmoid_FP16_Rank3Defaults", {1, 2, 8}, -5.0f, 5.0f, 16, false, {}, "Fp16", false, false, false, 21, ""},
    {"UnaryOp_HardSigmoid_FP16_Rank4CustomAttrs", {1, 2, 2, 4}, -5.0f, 5.0f, 16, false, {}, "Fp16", false, false, true, 21, ""},
};
}  // namespace onnxruntime::test
