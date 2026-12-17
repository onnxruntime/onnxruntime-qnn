// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct NmsTranslationSpec {
  const char* name;
  std::vector<int64_t> boxes_shape;
  std::vector<int64_t> scores_shape;
  int64_t max_boxes;
  float iou;
  float score;
};

// Common translation contracts from the five retiring CPU numerical cases.
inline const std::vector<NmsTranslationSpec> kNmsTranslationSpecs{
    {"Basic", {1, 6, 4}, {1, 1, 6}, 3, 0.5f, 0.0f},
    {"IouThresholdLow", {1, 4, 4}, {1, 1, 4}, 4, 0.3f, 0.0f},
    {"IouThresholdHigh", {1, 3, 4}, {1, 1, 3}, 3, 0.7f, 0.0f},
    {"ScoreThreshold", {1, 4, 4}, {1, 1, 4}, 4, 0.5f, 0.5f},
    {"MaxBoxesLimit", {1, 3, 4}, {1, 1, 3}, 1, 0.5f, 0.0f},
};

enum class NmsProfile { Float,
                        Uint8,
                        Uint16 };

struct NmsRuntimeSpec {
  const char* name;
  NmsProfile profile;
};

// Stable paired Session Snapshot / Accuracy scenario IDs. Keep dtypes distinct.
inline const std::vector<NmsRuntimeSpec> kNmsRuntimeSpecs{
    {"Float", NmsProfile::Float},
    {"QDQ_Uint8", NmsProfile::Uint8},
    {"QDQ_Uint16", NmsProfile::Uint16},
};

inline const std::vector<float> kNmsHtpBoxes{
    0.0f, 0.0f, 0.5f, 0.5f,
    0.0f, 0.1f, 0.5f, 0.6f,
    1.0f, 1.0f, 1.5f, 1.5f,
    1.0f, 1.1f, 1.5f, 1.6f};
inline const std::vector<float> kNmsHtpScores{0.9f, 0.75f, 0.95f, 0.5f};
inline constexpr float kNmsBoxesScale = 0.01f;
inline constexpr float kNmsScoresScale = 0.005f;

}  // namespace test
}  // namespace onnxruntime
