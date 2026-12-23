// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

// Definitions shared by ONNX operators owned by ReduceOpBuilder. No execution helpers.
enum class ReduceProfile { Float,
                           Int32,
                           U8,
                           S8,
                           Fp32AsFp16 };
enum class ReduceInputKind { Random,
                             Values,
                             EvenlySpaced };

struct ReduceSpec {
  const char* name;
  const char* op_type;
  ReduceProfile profile;
  int opset;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> axes;
  bool keepdims;
  ReduceInputKind input_kind = ReduceInputKind::Random;
  float input_min = -10.0f;
  float input_max = 10.0f;
  std::vector<float> input_values = {};
  bool tie_rounding_tolerance = false;
  bool unsupported_rank = false;
  bool shared_axes = false;
};

inline const std::vector<ReduceSpec> kReduceMaxHtpSpecs{
    {"ReduceMaxU8Opset18", "ReduceMax", ReduceProfile::U8, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxU8Opset13", "ReduceMax", ReduceProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxS8Opset18", "ReduceMax", ReduceProfile::S8, 18, {3, 3}, {1, 1}, {0, 1}, true, ReduceInputKind::EvenlySpaced},
};

inline const std::vector<ReduceSpec> kReduceSumHtpSpecs{
    // Preserve legacy provenance: the case name says Opset11, but its effective opset is 13.
    {"ReduceSumOpset11_5D_FP32_as_FP16", "ReduceSum", ReduceProfile::Fp32AsFp16, 13, {1, 12, 249, 2, 4}, {1, 12, 249, 2}, {-1}, false},
    {"ReduceSumU8Opset13", "ReduceSum", ReduceProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true},
    {"ReduceSumU8Opset13_LastAxis", "ReduceSum", ReduceProfile::U8, 13, {2, 2}, {2, 1}, {1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceSumU8Opset11", "ReduceSum", ReduceProfile::U8, 11, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true},
    {"ReduceSumS8Opset13", "ReduceSum", ReduceProfile::S8, 13, {3, 3}, {1, 1}, {0, 1}, true, ReduceInputKind::EvenlySpaced, -10.0f, 20.0f},
    {"ReduceSumS8Opset13_NoKeepDims", "ReduceSum", ReduceProfile::S8, 13, {3, 3}, {3}, {1}, false, ReduceInputKind::EvenlySpaced},
    {"ReduceSumS8Opset13_Rank5", "ReduceSum", ReduceProfile::S8, 13, {1, 3, 4, 4, 2}, {1, 1, 1, 1, 1}, {0, 1, 2, 3, 4}, true, ReduceInputKind::EvenlySpaced},
    {"ReduceSumU8Opset13_Rank5_LastAxis", "ReduceSum", ReduceProfile::U8, 13, {2, 12, 124, 2, 4}, {2, 12, 124, 2}, {-1}, false, ReduceInputKind::EvenlySpaced, -100.0f, 100.0f},
};

inline const ReduceSpec kReduceSumRank6Spec{
    "ReduceSumS8Opset13_Rank6_Unsupported", "ReduceSum", ReduceProfile::S8, 13, {1, 3, 4, 4, 2, 1}, {1, 3, 4, 4, 2}, {-1}, false, ReduceInputKind::EvenlySpaced, -10.0f, 10.0f, {}, false, true};

// Enhancement: two reductions of the same input share a single axes initializer.
inline const std::vector<ReduceSpec> kReduceSumEnhancementSpecs{
    {"ReduceSumU8Opset13_SharedAxes", "ReduceSum", ReduceProfile::U8, 13, {2, 2}, {2, 1}, {1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}, false, false, true},
};

}  // namespace test
}  // namespace onnxruntime
