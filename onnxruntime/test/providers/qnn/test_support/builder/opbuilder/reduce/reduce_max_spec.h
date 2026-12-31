// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

enum class ReduceMaxProfile { Float,
                              U8,
                              S8 };

struct ReduceMaxSpec {
  const char* case_id;
  ReduceMaxProfile profile;
  int opset;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> axes;
  bool keepdims;
  bool session_snapshot = false;
};

inline const std::vector<ReduceMaxSpec> kReduceMaxComponentSpecs{
    {"ReduceMaxOpset18", ReduceMaxProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxOpset13", ReduceMaxProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
};

inline const std::vector<ReduceMaxSpec> kReduceMaxHtpSpecs{
    {"ReduceMaxU8Opset18", ReduceMaxProfile::U8, 18, {2, 2}, {1, 1}, {0, 1}, true, true},
    {"ReduceMaxU8Opset13", ReduceMaxProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxS8Opset18", ReduceMaxProfile::S8, 18, {3, 3}, {1, 1}, {0, 1}, true},
};

}  // namespace onnxruntime::test
