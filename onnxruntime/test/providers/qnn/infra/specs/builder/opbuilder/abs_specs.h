// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Shared Abs scenarios for paired Snapshot and Accuracy tests.

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

enum class AbsDataType {
  UInt8,
  UInt16,
};

struct AbsSpec {
  const char* name;
  AbsDataType data_type;
  std::vector<int64_t> shape;
  std::vector<float> input_data;
};

// Exact GetFloatDataInRange(-10, 10, 6) values from both legacy Abs cases.
inline const std::vector<float> kAbsLegacyInputData = {-10.0f, -6.0f, -2.0f, 2.0f, 6.0f, 10.0f};

inline const std::vector<AbsSpec> kAbsSpecs = {
    {"Abs_U8", AbsDataType::UInt8, {1, 2, 3}, kAbsLegacyInputData},
    {"Abs_U16", AbsDataType::UInt16, {1, 2, 3}, kAbsLegacyInputData},
    // Enhancement: legacy interpolation has no zero; exercise it explicitly.
    {"Abs_U8_ZeroAndSignedValues", AbsDataType::UInt8, {2, 3}, {-10.0f, -2.0f, 0.0f, 0.5f, 2.0f, 10.0f}},
};

}  // namespace test
}  // namespace onnxruntime
