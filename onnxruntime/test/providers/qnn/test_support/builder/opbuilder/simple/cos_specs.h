// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>

namespace onnxruntime::test {

inline constexpr int kCosOpset = 11;
inline constexpr std::array<float, 6> kCosInput{-3.14159f, -1.5f, -0.5f, 0.0f, 1.5f, 3.14159f};
inline constexpr std::array<float, 6> kCosInaccurateFixedInput{-3.14159f, -1.88436f, -0.542863f, 0.0f, 1.05622f, 3.14159f};

}  // namespace onnxruntime::test
