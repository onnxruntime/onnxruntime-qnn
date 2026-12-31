// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime::test {
struct GeluSpec {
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
inline const std::vector<GeluSpec> kGeluG04Specs = {
    {"UnaryOp_Gelu", {1, 2, 3}, -10.0f, 10.0f, 6, false, {}, "QDQ", false, false, 11, "com.microsoft"},
    {"UnaryOp_Gelu_U16", {1, 2, 3}, -10.0f, 10.0f, 6, false, {-10.0f, -8.4f, 0.0f, 4.3f, 7.1f, 10.0f}, "QDQ", true, true, 11, "com.microsoft"},
};
struct GeluRank3Spec {
  const char* name;
  bool transpose_consumer;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> gelu_shape;
};
inline const GeluRank3Spec kGeluRank3WithTransposeSpec{"Rank3GeluWithTransposeConsumerIsFlattened", true, {1, 128, 16384}, {1, 16384, 32}, {16384, 128}};
inline const GeluRank3Spec kGeluRank3WithoutTransposeSpec{"Rank3GeluWithoutTransposeConsumerIsNotFlattened", false, {1, 2, 3}, {1, 2, 3}, {1, 2, 3}};
}  // namespace onnxruntime::test
