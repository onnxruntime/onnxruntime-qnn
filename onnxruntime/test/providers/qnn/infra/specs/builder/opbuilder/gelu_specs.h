// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {
namespace gelu_test {
enum class GeluKind { Direct,
                      Erf1,
                      Erf2,
                      Erf3,
                      Erf4,
                      ErfInternalQDQ,
                      ErfWrongSkip,
                      Tanh,
                      TanhSwapped,
                      TanhFp16,
                      TanhWrongCoeff,
                      TanhShared,
                      TanhSharedForward };
enum class GeluQuant { None,
                       U8,
                       U16 };
struct GeluSpec {
  const char* name;  // Shared Snapshot/Accuracy scenario ID and golden basename.
  GeluKind kind;
  std::vector<int64_t> shape;
  float minimum;
  float maximum;
  GeluQuant quant;
  bool use_mul;
  float tolerance;
  bool fused;
  bool enhancement;
};
inline const std::vector<GeluSpec> kGeluSpecs = {
    {"UnaryOp_Gelu", GeluKind::Direct, {1, 2, 3}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, true, false},
    {"UnaryOp_Gelu_U16", GeluKind::Direct, {1, 2, 3}, -10.000000f, 10.000000f, GeluQuant::U16, false, 0.006000f, true, false},
    {"GeluFusionPattern1_Float32_Div", GeluKind::Erf1, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern1_Float32_Mul", GeluKind::Erf1, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern2_Float32_Div", GeluKind::Erf2, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern2_Float32_Mul", GeluKind::Erf2, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern3_Float32_Div", GeluKind::Erf3, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern3_Float32_Mul", GeluKind::Erf3, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern4_Float32_Div", GeluKind::Erf4, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern4_Float32_Mul", GeluKind::Erf4, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern1_LargeInput", GeluKind::Erf1, {1, 128, 768}, -1.500000f, 1.500000f, GeluQuant::None, false, 0.002000f, true, false},
    {"GeluFusionPattern1_3D_Div", GeluKind::Erf1, {1, 16, 32}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern1_2D_Div", GeluKind::Erf1, {32, 512}, -1.500000f, 1.500000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern1_3D_Mul", GeluKind::Erf1, {1, 16, 32}, -1.000000f, 1.000000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern1_2D_Mul", GeluKind::Erf1, {32, 512}, -1.500000f, 1.500000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern2_LargeInput", GeluKind::Erf2, {1, 128, 768}, -1.500000f, 1.500000f, GeluQuant::None, false, 0.002000f, true, false},
    {"GeluFusionPattern2_3D_Div", GeluKind::Erf2, {1, 16, 32}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern2_2D_Div", GeluKind::Erf2, {32, 512}, -1.500000f, 1.500000f, GeluQuant::None, false, 0.006000f, true, false},
    {"GeluFusionPattern2_3D_Mul", GeluKind::Erf2, {1, 16, 32}, -1.000000f, 1.000000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern2_2D_Mul", GeluKind::Erf2, {32, 512}, -1.500000f, 1.500000f, GeluQuant::None, true, 0.006000f, true, false},
    {"GeluFusionPattern1_QDQ_U8_Div", GeluKind::Erf1, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, true, false},
    {"GeluFusionPattern1_QDQ_U8_Mul", GeluKind::Erf1, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, true, 0.006000f, true, false},
    {"GeluFusionPattern2_QDQ_U8_Div", GeluKind::Erf2, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, true, false},
    {"GeluFusionPattern2_QDQ_U8_Mul", GeluKind::Erf2, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, true, 0.006000f, true, false},
    {"GeluFusionPattern3_QDQ_U8_Div", GeluKind::Erf3, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, true, false},
    {"GeluFusionPattern3_QDQ_U8_Mul", GeluKind::Erf3, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, true, 0.006000f, true, false},
    {"GeluFusionPattern4_QDQ_U8_Div", GeluKind::Erf4, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, true, false},
    {"GeluFusionPattern4_QDQ_U8_Mul", GeluKind::Erf4, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, true, 0.006000f, true, false},
    {"GeluFusionPattern_QDQ_InternalQDQ_ShouldNotFuse", GeluKind::ErfInternalQDQ, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, false, false},
    {"GeluFusionPattern_QDQ_WrongSkipConnection_ShouldNotFuse", GeluKind::ErfWrongSkip, {1, 2, 3, 4}, -10.000000f, 10.000000f, GeluQuant::U8, false, 0.006000f, false, false},
    {"TanhGeluFusion_Float32_4D", GeluKind::Tanh, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"TanhGeluFusion_Float32_3D", GeluKind::Tanh, {1, 128, 768}, -1.500000f, 1.500000f, GeluQuant::None, false, 0.002000f, true, false},
    {"TanhGeluFusion_Float32_2D", GeluKind::Tanh, {32, 512}, -1.500000f, 1.500000f, GeluQuant::None, false, 0.006000f, true, false},
    {"TanhGeluFusion_Float32_SwappedInputs", GeluKind::TanhSwapped, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"TanhGeluFusion_Float16", GeluKind::TanhFp16, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"TanhGeluFusion_Float32_PeakSubstitutionError", GeluKind::Tanh, {1, 2, 3, 4}, -3.000000f, 3.000000f, GeluQuant::None, false, 0.006000f, true, false},
    {"TanhGeluFusion_WrongCoeff_ShouldNotFuse", GeluKind::TanhWrongCoeff, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, false, false},
    {"TanhGeluFusion_SharedIntermediate_ShouldNotFuse", GeluKind::TanhShared, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, false, false},
    {"TanhGeluFusion_SharedForwardIntermediate_ShouldNotFuse", GeluKind::TanhSharedForward, {1, 2, 3, 4}, -1.000000f, 1.000000f, GeluQuant::None, false, 0.006000f, false, false},
    {"Gelu_U16_NearZeroAndTails", GeluKind::Direct, {1, 2, 3}, -6.000000f, 6.000000f, GeluQuant::U16, false, 0.006000f, true, true},
};
enum class GeluScenarioGroup { Direct,
                               Fusion };

inline std::vector<GeluSpec> GeluSpecs(GeluScenarioGroup group) {
  std::vector<GeluSpec> result;
  for (const auto& spec : kGeluSpecs) {
    if ((spec.kind == GeluKind::Direct) == (group == GeluScenarioGroup::Direct)) result.push_back(spec);
  }
  return result;
}
}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
