// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace onnxruntime {
namespace test {

struct StftSpec {
  const char* name;
  bool scalar_int64 = false;
  bool constant_step = true;
  bool constant_length = true;
  bool has_window = true;
  bool has_length = true;
  bool rank2 = false;
  std::optional<int64_t> onesided = 1;
  bool signed_signal = false;

  bool IsStftFallback() const { return !constant_step || (has_length && !constant_length); }
  std::vector<int64_t> MakeStftInputShape() const { return rank2 ? std::vector<int64_t>{1, 128} : std::vector<int64_t>{1, 128, 1}; }
  std::vector<int64_t> MakeStftOutputShape() const { return {1, 15, onesided.value_or(1) ? 9 : 16, 2}; }
};

// Preserve each legacy source-case identity, including the duplicate accepted
// int32 setup. Add enhancements after the complete legacy population.
inline const std::vector<StftSpec>& GetStftSpecs() {
  static const std::vector<StftSpec> specs = {
      {"StftOp_DynamicFrameStep_FallsBack", false, false},
      {"StftOp_DynamicFrameLength_FallsBack", false, true, false},
      {"StftOp_Int32ConstantParameters"},
      {"StftOp_Int64ConstantParameters", true},
      {"StftOp_Int64DynamicFrameStep_FallsBack", true, false},
      {"StftOp_Int64DynamicFrameLength_FallsBack", true, true, false},
      {"StftOp_Float_WithWindowOnly", false, true, true, true, false},
      {"StftOp_Float_WithOnesidedFalse", false, true, true, true, true, false, 0},
      {"StftOp_Float_SimpleExample"},
      {"StftOp_Float_Rank2Signal", false, true, true, true, true, true},
      {"StftOp_Float_FrameLengthOnly", false, true, true, false},
      {"StftOp_Float_SignedSignal_DefaultOnesided", false, true, true, true, true, false, std::nullopt, true},
  };
  return specs;
}

// Snapshot and Accuracy use the same catalog, preserving exact one-to-one IDs.
inline std::vector<StftSpec> MakeStftGraphSpecs() {
  std::vector<StftSpec> specs;
  for (const auto& spec : GetStftSpecs()) {
    if (!spec.IsStftFallback()) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<StftSpec> MakeStftFallbackSpecs() {
  std::vector<StftSpec> specs;
  for (const auto& spec : GetStftSpecs()) {
    if (spec.IsStftFallback()) specs.push_back(spec);
  }
  return specs;
}

}  // namespace test
}  // namespace onnxruntime
