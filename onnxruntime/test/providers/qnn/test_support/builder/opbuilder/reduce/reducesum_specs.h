// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

enum class ReduceSumProfile { Float,
                              Int32,
                              U8,
                              S8,
                              Fp32AsFp16 };
enum class ReduceSumInputKind { Random,
                                Values,
                                EvenlySpaced };

struct ReduceSumSpec {
  const char* case_id;
  ReduceSumProfile profile;
  int opset;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> axes;
  bool keepdims;
  ReduceSumInputKind input_kind = ReduceSumInputKind::Random;
  float input_min = -10.0f;
  float input_max = 10.0f;
  std::vector<float> input_values = {};
  bool tie_rounding_tolerance = false;
  bool session_snapshot = false;
  bool shared_axes = false;
};

inline const std::vector<ReduceSumSpec> kReduceSumComponentSpecs{
    {"ReduceSumOpset13_Int32", ReduceSumProfile::Int32, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset11_Int32", ReduceSumProfile::Int32, 11, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset13_Float", ReduceSumProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset11_Float", ReduceSumProfile::Float, 11, {2, 2}, {1, 1}, {0, 1}, true},
};

inline const std::vector<ReduceSumSpec> kReduceSumHtpSpecs{
    // Preserve legacy provenance: the case name says Opset11, but its effective opset is 13.
    {"ReduceSumOpset11_5D_FP32_as_FP16", ReduceSumProfile::Fp32AsFp16, 13, {1, 12, 249, 2, 4}, {1, 12, 249, 2}, {-1}, false},
    {"ReduceSumU8Opset13", ReduceSumProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true, ReduceSumInputKind::Values, -10.0f, 10.0f, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true, true},
    {"ReduceSumU8Opset13_LastAxis", ReduceSumProfile::U8, 13, {2, 2}, {2, 1}, {1}, true, ReduceSumInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceSumU8Opset11", ReduceSumProfile::U8, 11, {2, 2}, {1, 1}, {0, 1}, true, ReduceSumInputKind::Values, -10.0f, 10.0f, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true},
    {"ReduceSumS8Opset13", ReduceSumProfile::S8, 13, {3, 3}, {1, 1}, {0, 1}, true, ReduceSumInputKind::EvenlySpaced, -10.0f, 20.0f},
    {"ReduceSumS8Opset13_NoKeepDims", ReduceSumProfile::S8, 13, {3, 3}, {3}, {1}, false, ReduceSumInputKind::EvenlySpaced},
    {"ReduceSumS8Opset13_Rank5", ReduceSumProfile::S8, 13, {1, 3, 4, 4, 2}, {1, 1, 1, 1, 1}, {0, 1, 2, 3, 4}, true, ReduceSumInputKind::EvenlySpaced},
    {"ReduceSumU8Opset13_Rank5_LastAxis", ReduceSumProfile::U8, 13, {2, 12, 124, 2, 4}, {2, 12, 124, 2}, {-1}, false, ReduceSumInputKind::EvenlySpaced, -100.0f, 100.0f},
    // Enhancement: two reductions share one axes initializer.
    {"ReduceSumU8Opset13_SharedAxes", ReduceSumProfile::U8, 13, {2, 2}, {2, 1}, {1}, true, ReduceSumInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}, false, true, true},
};

inline const ReduceSumSpec kReduceSumRank6Spec{
    "ReduceSumS8Opset13_Rank6_Unsupported", ReduceSumProfile::S8, 13, {1, 3, 4, 4, 2, 1}, {1, 3, 4, 4, 2}, {-1}, false, ReduceSumInputKind::EvenlySpaced, -10.0f, 10.0f};

}  // namespace onnxruntime::test
