// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

enum class TransposeProfile { Fp32,
                              Int32,
                              QdqU8 };

struct TransposeSpec {
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> perm;
  TransposeProfile profile;
  float input_min;
  float input_max;
  int opset;
  float fp32_tolerance;
  const char* expected_op;
};

// Preserve the three active legacy scenarios; helpers and executable builders stay in their tiers.
inline const TransposeSpec kTransposeNormalFp32 = {
    {1, 3, 224, 128}, {1, 224, 128, 3}, {0, 2, 3, 1}, TransposeProfile::Fp32, 0.0f, 10.0f, 13, 5e-3f, "Transpose"};
inline const TransposeSpec kTransposeNormalInt32 = {
    {1, 3, 224, 128}, {1, 224, 128, 3}, {0, 2, 3, 1}, TransposeProfile::Int32, -100.0f, 100.0f, 13, 1e-5f, "Transpose"};
inline const TransposeSpec kTransposeNormalQdqU8 = {
    {1, 3, 224, 128}, {1, 224, 128, 3}, {0, 2, 3, 1}, TransposeProfile::QdqU8, 0.0f, 1.0f, 18, 0.0f, "Transpose"};
}  // namespace test
}  // namespace onnxruntime
