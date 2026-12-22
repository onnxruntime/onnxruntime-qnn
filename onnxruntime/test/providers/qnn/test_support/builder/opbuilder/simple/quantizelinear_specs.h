// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct QuantizeLinearSpec {
  const char* name;
  int opset;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<float> input_data;
};

inline const QuantizeLinearSpec kQuantizeLinearTransposeU8Spec{
    "QuantizeLinearU8TransposeDefaultPerm", 13, {1, 2, 3}, {3, 2, 1}, {1.0f, 2.0f, 10.0f, 20.0f, 100.0f, 200.0f}};
inline const std::vector<float> kQuantizeLinearPerChannelScales{0.5f, 0.25f};
inline const std::vector<uint8_t> kQuantizeLinearPerChannelZeroPoints{0, 0};

}  // namespace onnxruntime::test
