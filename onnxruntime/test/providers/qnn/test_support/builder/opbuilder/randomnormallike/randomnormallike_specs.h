// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

enum class RandomNormalLikeQuantType { None,
                                       U8,
                                       U16,
                                       S8 };
enum class RandomNormalLikeOutputUse { QuantizedOnly,
                                       GraphOutput,
                                       FloatConsumer,
                                       TwoQuantizeConsumers };

struct RandomNormalLikeSpec {
  const char* name;
  bool input_fp16;
  bool output_fp16;
  bool has_seed;
  bool explicit_dtype;
  RandomNormalLikeOutputUse output_use;
  float mean;
  float scale;
  RandomNormalLikeQuantType input_quant;
  RandomNormalLikeQuantType output_quant;
  float output_quant_scale;
  int32_t output_zero_point;
  std::vector<int64_t> shape;
};

// Stable IDs correspond one-to-one to the legacy RandomNormalLike_<ID> cases.
// Inputs are literal: floating cases use 1..12; QDQ cases use ones and, when
// present, quant_input is filled with its zero point (U8=12, U16=2000, S8=0).
// Input DQ scale is 0.125; the second Q consumer is U16, scale=0.0005, zp=10000.
// These are independent encodings, never derived from generator samples.
inline const std::vector<RandomNormalLikeSpec> kRandomNormalLikeSpecs{
    {"FP16", true, true, true, false, RandomNormalLikeOutputUse::GraphOutput, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"FP16_NoSeed", true, true, false, false, RandomNormalLikeOutputUse::GraphOutput, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"FP16_ExplicitDtype", false, true, true, true, RandomNormalLikeOutputUse::GraphOutput, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"FP16_AddDownstream", true, true, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"FP32", false, false, true, false, RandomNormalLikeOutputUse::GraphOutput, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"FP32_NoSeed", false, false, false, false, RandomNormalLikeOutputUse::GraphOutput, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"FP32_ExplicitDtype", true, false, true, true, RandomNormalLikeOutputUse::GraphOutput, 0.5f, 1.5f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
    {"QDQ_U8_OutputOnly", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::U8, 0.05f, 100, {2, 3}},
    {"QDQ_U8_InputDQ", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::U8, RandomNormalLikeQuantType::U8, 0.05f, 100, {2, 3}},
    {"QDQ_U16_OutputOnly", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::U16, 0.0005f, 10000, {2, 3}},
    {"QDQ_U16_InputDQ", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::U16, RandomNormalLikeQuantType::U16, 0.0005f, 10000, {2, 3}},
    {"QDQ_S8_SeparateQuantize", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::S8, 0.05f, 0, {2, 3}},
    {"QDQ_U8_FloatGraphOutput", false, false, true, false, RandomNormalLikeOutputUse::GraphOutput, 0.2f, 1, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::U8, 1.0f / 256, 100, {2, 128}},
    {"QDQ_U8_InputDQ_U16_Output", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::U8, RandomNormalLikeQuantType::U16, 0.0005f, 10000, {2, 3}},
    {"QDQ_U16_InputDQ_U8_Output", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::U16, RandomNormalLikeQuantType::U8, 0.05f, 100, {2, 3}},
    {"QDQ_U8_FloatConsumer", false, false, true, false, RandomNormalLikeOutputUse::FloatConsumer, 1, 0.25f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::U8, 0.05f, 100, {2, 3}},
    {"QDQ_TwoQuantizeConsumers", false, false, true, false, RandomNormalLikeOutputUse::TwoQuantizeConsumers, 1, 0.25f, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::U8, 0.05f, 100, {2, 3}},
    {"QDQ_U16_FloatGraphOutput", false, false, true, false, RandomNormalLikeOutputUse::GraphOutput, 0.2f, 1, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::U16, 1.0f / 65536, 10000, {2, 128}},
    {"QDQ_S8_InputDQ_SeparateQuantize", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 1, 0.25f, RandomNormalLikeQuantType::S8, RandomNormalLikeQuantType::S8, 0.05f, 0, {2, 3}},
    {"AddDownstream", false, false, true, false, RandomNormalLikeOutputUse::QuantizedOnly, 0, 1, RandomNormalLikeQuantType::None, RandomNormalLikeQuantType::None, 0, 0, {1, 4, 3}},
};

// Float-only translation needs no ORT selector/partition; QDQ grouping does.
// These subsets preserve the original scenario definitions and Accuracy IDs.
inline const std::vector<RandomNormalLikeSpec> kRandomNormalLikeFloatSpecs{
    kRandomNormalLikeSpecs[0], kRandomNormalLikeSpecs[1], kRandomNormalLikeSpecs[2], kRandomNormalLikeSpecs[3],
    kRandomNormalLikeSpecs[4], kRandomNormalLikeSpecs[5], kRandomNormalLikeSpecs[6], kRandomNormalLikeSpecs[19]};
inline const std::vector<RandomNormalLikeSpec> kRandomNormalLikeQDQSpecs{
    kRandomNormalLikeSpecs[7], kRandomNormalLikeSpecs[8], kRandomNormalLikeSpecs[9], kRandomNormalLikeSpecs[10],
    kRandomNormalLikeSpecs[11], kRandomNormalLikeSpecs[12], kRandomNormalLikeSpecs[13], kRandomNormalLikeSpecs[14],
    kRandomNormalLikeSpecs[15], kRandomNormalLikeSpecs[16], kRandomNormalLikeSpecs[17], kRandomNormalLikeSpecs[18]};

}  // namespace test
}  // namespace onnxruntime
