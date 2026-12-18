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

}  // namespace test
}  // namespace onnxruntime
