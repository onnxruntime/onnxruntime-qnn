// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Shared legacy setup for Identity graph and numerical tests.

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

enum class IdentityDataKind {
  Float,
  Int32,
  QDQUint8,
};

struct IdentitySpec {
  const char* name;
  IdentityDataKind kind;
  std::vector<int64_t> shape;
  float float_min;
  float float_max;
  int32_t int_min;
  int32_t int_max;
  float output_scale_factor;
  int opset;
};

inline const std::vector<IdentitySpec> kIdentitySpecs = {
    {"Identity_U8_QParamSnap_Rank4", IdentityDataKind::QDQUint8, {1, 3, 4, 4}, 0.0f, 1.0f, 0, 0, 1.0001f, 18},
    {"Identity_F32_Rank4", IdentityDataKind::Float, {1, 3, 4, 4}, 0.0f, 10.0f, 0, 0, 1.0f, 13},
    {"Identity_I32_Rank4", IdentityDataKind::Int32, {1, 3, 4, 4}, 0.0f, 0.0f, -100, 100, 1.0f, 13},
    {"Identity_F32_Rank1", IdentityDataKind::Float, {16}, 0.0f, 10.0f, 0, 0, 1.0f, 13},
};

}  // namespace test
}  // namespace onnxruntime
