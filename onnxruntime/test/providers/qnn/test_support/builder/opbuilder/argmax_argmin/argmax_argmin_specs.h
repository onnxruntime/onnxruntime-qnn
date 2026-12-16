// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

// Supported Accuracy cases share their shapes, attributes and input range with Snapshot.
struct ArgMaxMinSpec {
  const char* op_type;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::optional<int64_t> axis;
  std::optional<int64_t> keepdims;
};

inline constexpr float kArgMaxMinInputMin = -10.0f;
inline constexpr float kArgMaxMinInputMax = 10.0f;
inline constexpr int kArgMaxMinOpset = 13;

inline std::vector<ONNX_NAMESPACE::AttributeProto> GetArgMaxMinAttributes(const ArgMaxMinSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
  if (spec.axis) attrs.push_back(test::MakeAttribute("axis", *spec.axis));
  if (spec.keepdims) attrs.push_back(test::MakeAttribute("keepdims", *spec.keepdims));
  return attrs;
}

inline const std::vector<ArgMaxMinSpec> kArgMaxMinDefaultAttrsSpecs = {
    {"ArgMax", {1, 3, 4}, {1, 3, 4}, std::nullopt, std::nullopt},
    {"ArgMin", {1, 3, 4, 4}, {1, 3, 4, 4}, std::nullopt, std::nullopt},
};

inline const std::vector<ArgMaxMinSpec> kArgMaxMinAxisLastSpecs = {
    {"ArgMax", {1, 3, 4, 4}, {1, 3, 4, 1}, -1, std::nullopt},
    {"ArgMin", {1, 3, 4, 4}, {1, 3, 4, 1}, -1, std::nullopt},
};

inline const std::vector<ArgMaxMinSpec> kArgMaxMinKeepDimsFalseSpecs = {
    {"ArgMax", {1, 3, 4, 4}, {1, 3, 4}, -1, 0},
    {"ArgMin", {1, 3, 4, 4}, {3, 4, 4}, std::nullopt, 0},
};

}  // namespace test
}  // namespace onnxruntime
