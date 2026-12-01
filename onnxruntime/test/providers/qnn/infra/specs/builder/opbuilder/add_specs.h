// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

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
inline const std::vector<AddSpec> kAddSpecs = {
    {"Add_U8_4D", AddScenario::U8, 17},
    {"Add_U16_4D", AddScenario::U16, 17},
    {"Add_U8_U16_ExplicitConvert", AddScenario::ExplicitConvert, 18},
    {"Add_U8_S8_SameWidth", AddScenario::MixedSignedness, 21},
    {"Add_FP64_StaticBroadcast", AddScenario::FP64, 17},
    {"Add_U8_StaticBroadcast", AddScenario::StaticBroadcastU8, 17},
};

inline std::vector<TestInputDef<float>> AddInputDefs(AddScenario scenario) {
  if (scenario == AddScenario::U8) {
    // Fresh ModelTestBuilders retain the legacy generator, seed and input draw order.
    return {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
            TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)};
  }
  if (scenario == AddScenario::StaticBroadcastU8) {
    return {TestInputDef<float>({1, 2, 2, 2}, false, {-4.0f, -2.0f, 0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f}),
            TestInputDef<float>({2}, true, {1.0f, -1.0f})};
  }
  const auto input0 = GetFloatDataInRange(-10.0f, 10.0f, 8);
  const auto input1 = scenario == AddScenario::U16 ? input0 : GetFloatDataInRange(-20.0f, 20.0f, 8);
  return {TestInputDef<float>({1, 2, 2, 2}, false, input0),
          TestInputDef<float>({1, 2, 2, 2}, false, input1)};
}

}  // namespace test
}  // namespace onnxruntime
