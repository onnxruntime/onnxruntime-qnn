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

enum class NmsProfile { Float,
                        Uint8,
                        Uint16 };

struct NmsRuntimeSpec {
  const char* name;
  NmsProfile profile;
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
