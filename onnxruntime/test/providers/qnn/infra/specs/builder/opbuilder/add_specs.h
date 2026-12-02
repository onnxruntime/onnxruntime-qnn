// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

namespace onnxruntime {
namespace test {

enum class AddScenario { U8,
                         U16,
                         ExplicitConvert,
                         MixedSignedness,
                         FP64,
                         StaticBroadcastU8 };

struct AddSpec {
  const char* name;
  AddScenario scenario;
  int opset;
};

// The first five IDs correspond to distinct legacy dtype/options/skip profiles.
// StaticBroadcastU8 is an enhancement, not a replacement for a legacy case.
inline constexpr AddSpec kAddU8{"Add_U8_4D", AddScenario::U8, 17};
inline constexpr AddSpec kAddU16{"Add_U16_4D", AddScenario::U16, 17};
inline constexpr AddSpec kAddExplicitConvert{"Add_U8_U16_ExplicitConvert", AddScenario::ExplicitConvert, 18};
inline constexpr AddSpec kAddMixedSignedness{"Add_U8_S8_SameWidth", AddScenario::MixedSignedness, 21};
inline constexpr AddSpec kAddFP64{"Add_FP64_StaticBroadcast", AddScenario::FP64, 17};
inline constexpr AddSpec kAddStaticBroadcastU8{"Add_U8_StaticBroadcast", AddScenario::StaticBroadcastU8, 17};

inline const std::vector<AddSpec> kAddSpecs = {
    kAddU8, kAddU16, kAddExplicitConvert, kAddMixedSignedness, kAddFP64, kAddStaticBroadcastU8};

}  // namespace test
}  // namespace onnxruntime
