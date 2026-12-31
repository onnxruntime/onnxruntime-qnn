// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

inline constexpr int kGroupNormalizationOpset = 21;
inline constexpr float kGroupNormalizationDefaultEpsilon = 1e-5f;

struct GroupNormalizationFloatSpec {
  const char* name;
  std::vector<int64_t> shape;
  std::vector<float> input;
  std::vector<float> scale;
  std::vector<float> bias;
  int64_t groups;
  float epsilon;
};

inline const std::vector<float> kGroupNormalizationTwoChannelInput{
    0.1f, 0.3f, 0.5f, 0.7f, 0.2f, 0.4f, 0.6f, 0.8f,
    0.15f, 0.35f, 0.55f, 0.75f, 0.25f, 0.45f, 0.65f, 0.85f,
    0.12f, 0.32f, 0.52f, 0.72f, 0.22f, 0.42f, 0.62f, 0.82f};

inline const GroupNormalizationFloatSpec kGroupNormalizationFloatDefault{
    "GroupNorm_Float_Default", {1, 2, 3, 4}, kGroupNormalizationTwoChannelInput, {1.0f, 2.0f}, {0.1f, 0.2f}, 1, kGroupNormalizationDefaultEpsilon};

inline const GroupNormalizationFloatSpec kGroupNormalizationFloatMultipleGroups{
    "GroupNorm_Float_MultipleGroups",
    {1, 4, 3, 4},
    {0.1f, 0.3f, 0.5f, 0.7f, 0.2f, 0.4f, 0.6f, 0.8f,
     0.15f, 0.35f, 0.55f, 0.75f, 0.25f, 0.45f, 0.65f, 0.85f,
     0.12f, 0.32f, 0.52f, 0.72f, 0.22f, 0.42f, 0.62f, 0.82f,
     0.11f, 0.31f, 0.51f, 0.71f, 0.21f, 0.41f, 0.61f, 0.81f,
     0.13f, 0.33f, 0.53f, 0.73f, 0.23f, 0.43f, 0.63f, 0.83f,
     0.14f, 0.34f, 0.54f, 0.74f, 0.24f, 0.44f, 0.64f, 0.84f},
    {1.0f, 2.0f, 0.5f, 1.5f},
    {0.1f, 0.2f, 0.3f, 0.4f},
    2,
    kGroupNormalizationDefaultEpsilon};

inline const GroupNormalizationFloatSpec kGroupNormalizationFloatLargeEpsilon{
    "GroupNorm_Float_LargeEpsilon", {1, 2, 3, 4}, kGroupNormalizationTwoChannelInput, {1.0f, 2.0f}, {0.1f, 0.2f}, 1, 0.1f};

inline const GroupNormalizationFloatSpec kGroupNormalizationFloat3D{
    "GroupNorm_Float_3D", {1, 4, 4}, {0.1f, 0.3f, 0.5f, 0.7f, 0.2f, 0.4f, 0.6f, 0.8f, 0.15f, 0.35f, 0.55f, 0.75f, 0.25f, 0.45f, 0.65f, 0.85f}, {1.0f, 2.0f, 0.5f, 1.5f}, {0.1f, 0.2f, 0.3f, 0.4f}, 2, kGroupNormalizationDefaultEpsilon};

inline constexpr char kGroupNormalizationQDQU16Name[] = "GroupNormQdqU16U16";
inline const std::vector<int64_t> kGroupNormalizationQDQU16Shape{1, 8, 4, 4};
inline constexpr int64_t kGroupNormalizationQDQU16Groups = 4;
inline constexpr float kGroupNormalizationQDQU16InputMin = -1.0f;
inline constexpr float kGroupNormalizationQDQU16InputMax = 1.0f;
inline constexpr float kGroupNormalizationQDQU16ScaleMin = 0.5f;
inline constexpr float kGroupNormalizationQDQU16ScaleMax = 1.5f;
inline constexpr float kGroupNormalizationQDQU16BiasMin = -0.1f;
inline constexpr float kGroupNormalizationQDQU16BiasMax = 0.1f;

}  // namespace onnxruntime::test
