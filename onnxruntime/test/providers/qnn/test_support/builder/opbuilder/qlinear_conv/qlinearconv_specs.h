// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace onnxruntime {
namespace test {

enum class QLinearConvDTypes { U8,
                               S8,
                               MixedU8S8U8 };

struct QLinearConvSpec {
  const char* name;
  std::vector<int64_t> x_shape;
  std::vector<int64_t> w_shape;
  std::vector<int64_t> output_shape;
  QLinearConvDTypes dtypes = QLinearConvDTypes::U8;
  bool has_bias = false;
  bool per_channel_weight = false;
  std::vector<int64_t> strides = {};
  std::vector<int64_t> pads = {};
  std::vector<int64_t> dilations = {};
  int64_t group = 1;
  std::string auto_pad = "NOTSET";
  int opset = 10;
};

// Same source-order numerical variants as qlinear_conv_test.cc. Neither the
// per-channel bias payload nor the mixed signedness range is changed here.
inline const std::vector<QLinearConvSpec> kQLinearConvSpecs = {
    {"u8_Basic2D", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}},
    {"u8_Bias", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::U8, true},
    {"u8_Strides", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 3, 3}, QLinearConvDTypes::U8, false, false, {2, 2}},
    {"u8_Pads", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 8, 8}, QLinearConvDTypes::U8, false, false, {}, {1, 1, 1, 1}},
    {"u8_AutoPadSameUpper", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 8, 8}, QLinearConvDTypes::U8, false, false, {}, {}, {}, 1, "SAME_UPPER"},
    {"u8_Depthwise", {1, 4, 8, 8}, {4, 1, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::U8, false, false, {}, {}, {}, 4},
    {"u8_PerChannelWeight", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::U8, false, true},
    {"u8_PerChannelWeight_Bias", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::U8, true, true},
    {"u8_Conv1D", {1, 2, 8}, {3, 2, 3}, {1, 3, 6}},
    {"u8_Conv3D", {1, 2, 5, 5, 5}, {3, 2, 3, 3, 3}, {1, 3, 3, 3, 3}},
    {"s8_Basic2D", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::S8},
    {"s8_PerChannelWeight", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::S8, false, true},
    {"Mixed_u8s8u8", {1, 3, 8, 8}, {4, 3, 3, 3}, {1, 4, 6, 6}, QLinearConvDTypes::MixedU8S8U8},
};

}  // namespace test
}  // namespace onnxruntime
