// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

enum class FusedMatMulData { Fp32,
                             Fp16,
                             QDQU8,
                             QDQU16 };

struct FusedMatMulSpec {
  const char* name;
  std::vector<int64_t> a_shape;
  std::vector<int64_t> b_shape;
  std::vector<int64_t> output_shape;
  FusedMatMulData data = FusedMatMulData::Fp32;
  bool trans_a = false;
  bool trans_b = false;
  std::vector<uint32_t> batch_perm_a{};
  std::vector<uint32_t> batch_perm_b{};
  float alpha = 1.0f;
};

inline constexpr int kFusedMatMulOpset = 13;
inline constexpr char kFusedMatMulInputA[] = "input_a";
inline constexpr char kFusedMatMulInputB[] = "input_b";
inline constexpr char kFusedMatMulOutput[] = "output";
inline constexpr char kFusedMatMulNode[] = "fused_matmul";

inline const FusedMatMulSpec kFusedMatMulComponentSpecs[]{
    {"Fp32TransposeA", {3, 2}, {3, 4}, {2, 4}, FusedMatMulData::Fp32, true},
    {"TransposeB", {2, 3}, {2, 3}, {2, 2}, FusedMatMulData::Fp32, false, true},
    {"Fp32CustomAlpha", {2, 3}, {3, 2}, {2, 2}, FusedMatMulData::Fp32, false, false, {}, {}, 0.5f},
    {"HigherRank", {2, 3, 4}, {2, 4, 5}, {2, 3, 5}},
    {"TransposeBatchAndMatrixB", {2, 5, 3}, {4, 2, 3}, {2, 5, 4}, FusedMatMulData::Fp32, false, true, {}, {1, 2, 0}},
};

inline const FusedMatMulSpec kFusedMatMulFloatSpecs[]{
    {"Fp32Default", {2, 3}, {3, 2}, {2, 2}},
    {"Fp16CustomAlpha", {2, 3}, {3, 2}, {2, 2}, FusedMatMulData::Fp16, false, false, {}, {}, 0.5f},
    {"Fp16TransposeACustomAlpha", {3, 2}, {3, 4}, {2, 4}, FusedMatMulData::Fp16, true, false, {}, {}, 1.702f},
    {"Fp32BatchTranspose", {2, 2, 4}, {2, 4, 5}, {2, 2, 5}, FusedMatMulData::Fp32, false, false, {1, 0, 2}},
};

inline const FusedMatMulSpec kFusedMatMulQDQSpecs[]{
    {"QDQU8Default", {2, 3}, {3, 2}, {2, 2}, FusedMatMulData::QDQU8},
    {"QDQU8BatchTranspose", {2, 2, 4}, {2, 4, 5}, {2, 2, 5}, FusedMatMulData::QDQU8, false, false, {1, 0, 2}},
    {"QDQU16Default", {2, 3}, {3, 2}, {2, 2}, FusedMatMulData::QDQU16},
    {"QDQU16BatchTranspose", {2, 2, 4}, {2, 4, 5}, {2, 2, 5}, FusedMatMulData::QDQU16, false, false, {1, 0, 2}},
};

}  // namespace onnxruntime::test
