// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

namespace onnxruntime::test {

inline constexpr std::array<int64_t, 3> kTanShape{1, 2, 3};
inline constexpr std::array<float, 6> kTanFp32Data{0.1f, 0.5f, 1.0f, -0.5f, 0.3f, -1.0f};
inline constexpr float kTanQDQMin = -1.0f;
inline constexpr float kTanQDQMax = 1.0f;
inline constexpr int kTanFp32Opset = 13;
inline constexpr int kTanQDQOpset = 11;

}  // namespace onnxruntime::test
