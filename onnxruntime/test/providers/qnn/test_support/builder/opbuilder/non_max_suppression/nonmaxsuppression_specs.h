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

// Common translation contracts covered by the legacy CPU cases.
inline const std::vector<NmsTranslationSpec> kNmsTranslationSpecs{
    {"NonMaxSuppression_Basic", {1, 6, 4}, {1, 1, 6}, 3, 0.5f, 0.0f},
    {"NonMaxSuppression_IouThresholdLow", {1, 4, 4}, {1, 1, 4}, 4, 0.3f, 0.0f},
    {"NonMaxSuppression_IouThresholdHigh", {1, 3, 4}, {1, 1, 3}, 3, 0.7f, 0.0f},
    {"NonMaxSuppression_ScoreThreshold", {1, 4, 4}, {1, 1, 4}, 4, 0.5f, 0.5f},
    {"NonMaxSuppression_MaxBoxesLimit", {1, 3, 4}, {1, 1, 3}, 1, 0.5f, 0.0f},
};

enum class NmsProfile { Float,
                        Uint8,
                        Uint16 };

struct NmsRuntimeSpec {
  const char* name;
  NmsProfile profile;
};

// Shared scenario IDs for the graph tiers and Accuracy.
inline const std::vector<NmsRuntimeSpec> kNmsRuntimeSpecs{
    {"NonMaxSuppression_HTP_Float", NmsProfile::Float},
    {"NonMaxSuppression_HTP_QDQ_Uint8", NmsProfile::Uint8},
    {"NonMaxSuppression_HTP_QDQ_Uint16", NmsProfile::Uint16},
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
