// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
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

  bool FallsBack() const { return !constant_step || (has_length && !constant_length); }
  std::vector<int64_t> SignalShape() const { return rank2 ? std::vector<int64_t>{1, 128} : std::vector<int64_t>{1, 128, 1}; }
  std::vector<int64_t> OutputShape() const { return {1, 15, onesided.value_or(1) ? 9 : 16, 2}; }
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

inline std::vector<StftSpec> GetStftSnapshotSpecs() {
  std::vector<StftSpec> specs;
  for (const auto& spec : GetStftSpecs()) {
    if (!spec.FallsBack()) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<float> MakeStftSignal(const StftSpec& spec) {
  std::vector<float> values(128, 1.0f);
  if (spec.signed_signal) {
    // Fixed binary fractions exercise nonzero spectral components without a
    // random generator or dependence on seed/draw order.
    constexpr float pattern[] = {0.0f, 0.0078125f, -0.015625f, 0.0234375f,
                                 0.0f, -0.0078125f, 0.015625f, -0.0234375f};
    for (size_t i = 0; i < values.size(); ++i) values[i] = pattern[i % 8];
  }
  return values;
}

// Same raw-data calls and input creation order as legacy MakeTestInput. Keep
// this short adapter independent of the mock/session API header boundary.
template <typename Scalar, typename ModelBuilder>
inline void BuildStftModelWithScalar(ModelBuilder& builder, const StftSpec& spec) {
  builder.template MakeInput<float>("signal", spec.SignalShape(), MakeStftSignal(spec));
  if (spec.constant_step) {
    builder.template MakeInitializer<Scalar>("frame_step", {}, std::vector<Scalar>{8});
  } else {
    builder.template MakeInput<Scalar>("frame_step", {}, std::vector<Scalar>{8});
  }
  if (spec.has_window) builder.template MakeInitializer<float>("window", {16}, std::vector<float>(16, 1.0f));
  if (spec.has_length) {
    if (spec.constant_length) {
      builder.template MakeInitializer<Scalar>("frame_length", {}, std::vector<Scalar>{16});
    } else {
      builder.template MakeInput<Scalar>("frame_length", {}, std::vector<Scalar>{16});
    }
  }
  std::vector<std::string> inputs{"signal", "frame_step"};
  if (spec.has_window || spec.has_length) inputs.push_back(spec.has_window ? "window" : "");
  if (spec.has_length) inputs.push_back("frame_length");
  builder.MakeOutput("Y");
  if (spec.onesided) {
    builder.AddNode("STFT", "STFT", inputs, {"Y"}, "",
                    {builder.MakeScalarAttribute("onesided", *spec.onesided)});
  } else {
    builder.AddNode("STFT", "STFT", inputs, {"Y"}, "");
  }
}

template <typename ModelBuilder>
inline void BuildStftModel(ModelBuilder& builder, const StftSpec& spec) {
  if (spec.scalar_int64) {
    BuildStftModelWithScalar<int64_t>(builder, spec);
  } else {
    BuildStftModelWithScalar<int32_t>(builder, spec);
  }
}

}  // namespace test
}  // namespace onnxruntime
