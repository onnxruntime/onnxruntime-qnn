// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "onnxruntime_c_api.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime {
namespace test {

enum class FlattenProfile { Float,
                            Int32,
                            QdqU8,
                            QdqU16,
                            QdqU8GraphIO };

// FP32 specs cover Component translation; HTP specs pair Snapshot and Accuracy.
struct FlattenSpec {
  const char* name;
  FlattenProfile profile;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::optional<int64_t> axis;
  RandomFloatInputSpec input_data{-10.0f, 10.0f, 2345};
};

inline const std::vector<FlattenSpec> kFlattenSpecs = {
    {"Rank4_Axis0_Fp32", FlattenProfile::Float, {1, 3, 4, 4}, {1, 48}, 0},
    {"Rank4_AxisNeg1_Fp32", FlattenProfile::Float, {1, 3, 4, 4}, {12, 4}, -1},
    {"Rank5_Axis2_Fp32", FlattenProfile::Float, {1, 2, 3, 4, 4}, {2, 48}, 2},
    {"Rank4_Axis0_QdqU8", FlattenProfile::QdqU8, {1, 3, 4, 4}, {1, 48}, 0},
    {"Rank4_Axis0_QdqU16_Contrib", FlattenProfile::QdqU16, {1, 3, 4, 4}, {1, 48}, 0},
    {"Rank4_AxisNeg1_QdqU8", FlattenProfile::QdqU8, {1, 3, 4, 4}, {12, 4}, -1},
    {"Rank4_AxisNeg1_QdqU16_Contrib", FlattenProfile::QdqU16, {1, 3, 4, 4}, {12, 4}, -1},
    {"Rank5_Axis2_QdqU8_GraphIO", FlattenProfile::QdqU8GraphIO, {1, 2, 3, 4, 5}, {2, 60}, 2},
    {"Rank4_Axis2_Int32", FlattenProfile::Int32, {1, 3, 2, 2}, {3, 4}, 2},
    {"Rank5_Axis2_Int32", FlattenProfile::Int32, {1, 3, 2, 2, 2}, {3, 8}, 2},
};

inline std::vector<FlattenSpec> GetFlattenHtpSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile != FlattenProfile::Float) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<FlattenSpec> GetFlattenComponentSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile == FlattenProfile::Float) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<FlattenSpec> GetFlattenOpBuilderSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile != FlattenProfile::Float && spec.profile != FlattenProfile::QdqU8GraphIO) {
      specs.push_back(spec);
    }
  }
  return specs;
}

inline std::vector<FlattenSpec> GetFlattenGraphIoSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile == FlattenProfile::QdqU8GraphIO) specs.push_back(spec);
  }
  return specs;
}

// Preserve the legacy rank-5 DQ -> Flatten -> Q model without standalone Q/DQ.
template <typename ModelBuilder>
inline void BuildFlattenGraphIoModel(ModelBuilder& builder, const FlattenSpec& spec) {
  builder.template MakeInput<uint8_t>("X", spec.input_shape, 0, 255);
  builder.template AddDequantizeLinearNode<uint8_t>("dq", "X", 1.0f, 0, "dq_out");
  builder.AddNode("flatten", "Flatten", {"dq_out"}, {"flatten_out"}, "",
                  {builder.MakeScalarAttribute("axis", *spec.axis)});
  builder.template AddQuantizeLinearNode<uint8_t>("q", "flatten_out", 1.0f, 0, "Y");
  builder.MakeOutput("Y");
}

}  // namespace test
}  // namespace onnxruntime
