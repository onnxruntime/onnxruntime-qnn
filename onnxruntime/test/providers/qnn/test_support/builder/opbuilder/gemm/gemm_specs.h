// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace onnxruntime::test {

enum class GemmInputPattern { Linear,
                              RowBroadcast,
                              Wide,
                              PerChannel };
enum class GemmPrecision { U8,
                           U16 };
enum class GemmRuntimeGate { None,
                             NonLinux,
                             LinuxMismatch,
                             AboveV68 };

struct GemmSpec {
  int64_t m;
  int64_t k;
  int64_t n;
  bool static_b;
  bool static_c;
  bool trans_a = false;
  bool trans_b = false;
  bool has_bias = true;
  bool beta_zero = false;
  GemmInputPattern pattern = GemmInputPattern::Linear;
};

struct GemmQDQSpec {
  GemmSpec shape;
  GemmPrecision activation = GemmPrecision::U8;
  GemmPrecision weight = GemmPrecision::U8;
  float tolerance = 0.004f;
  bool v79_tie_rounding = false;
  GemmRuntimeGate gate = GemmRuntimeGate::None;
};

inline constexpr GemmQDQSpec kDynamicBiasU8{{1, 6, 4, true, false}};
inline constexpr GemmQDQSpec kAllDynamicU16{{1, 6, 4, false, false}, GemmPrecision::U16, GemmPrecision::U16, 0.004f, false, GemmRuntimeGate::NonLinux};
inline constexpr GemmQDQSpec kBroadcastDynamic{{2, 4, 3, false, false, false, false, true, false,
                                                GemmInputPattern::RowBroadcast},
                                               GemmPrecision::U8,
                                               GemmPrecision::U8,
                                               0.00410f};
inline constexpr GemmQDQSpec kBroadcastStaticB{{2, 4, 3, true, false, false, false, true, false,
                                                GemmInputPattern::RowBroadcast},
                                               GemmPrecision::U8,
                                               GemmPrecision::U8,
                                               0.00410f};
inline constexpr GemmQDQSpec kBroadcastStaticBC{{2, 4, 3, true, true, false, false, true, false,
                                                 GemmInputPattern::RowBroadcast},
                                                GemmPrecision::U8,
                                                GemmPrecision::U8,
                                                0.00410f};
inline constexpr GemmQDQSpec kDynamicBiasU16{{1, 6, 4, true, false}, GemmPrecision::U16, GemmPrecision::U16, 0.004f, false, GemmRuntimeGate::LinuxMismatch};
inline constexpr GemmQDQSpec kDynamicBiasU16U8{{1, 6, 4, true, false}, GemmPrecision::U16, GemmPrecision::U8};
inline constexpr GemmQDQSpec kStaticBias{{1, 6, 4, false, true}};
inline constexpr GemmQDQSpec kStaticBC{{1, 6, 4, true, true}};
inline constexpr GemmQDQSpec kZeroBeta{{1, 6, 4, true, true, false, false, true, true}};
inline constexpr GemmQDQSpec kTransABStaticU8{{1, 6, 4, true, true, true, true},
                                              GemmPrecision::U8,
                                              GemmPrecision::U8,
                                              0.004f,
                                              true};
inline constexpr GemmQDQSpec kTransABStaticU16U8{{1, 6, 4, true, true, true, true}, GemmPrecision::U16, GemmPrecision::U8};
inline constexpr GemmQDQSpec kTransABDynamic{{1, 6, 4, false, false, true, true},
                                             GemmPrecision::U8,
                                             GemmPrecision::U8,
                                             0.004f,
                                             true};

struct GemmMixedPrecisionSpec {
  bool widen_activation;
  bool with_bias;
};

struct GemmWeightOnlySpec {
  bool trans_b = false;
  bool with_weight_q = false;
  float alpha = 1.0f;
};

struct GemmBlockSpec {
  int64_t m = 2;
  int64_t k = 16;
  int64_t n = 4;
  int64_t block_size = 8;
  bool trans_b = false;
  bool with_bias = false;
  unsigned weight_bits = 4;
  bool unsigned_weight = false;
  bool trans_a = false;
  bool rank2_bias = false;
  bool per_channel_bias = false;
  bool u8_output = false;
  bool optimize = false;
};

inline constexpr GemmBlockSpec kBlockTransB{};
inline constexpr GemmBlockSpec kBlockPretransposed{2, 16, 4, 8, true};
inline constexpr GemmBlockSpec kBlockTransA{2, 16, 4, 8, false, false, 4, false, true};
inline constexpr GemmBlockSpec kBlockTransAAndB{2, 16, 4, 8, true, false, 4, false, true};
inline constexpr GemmBlockSpec kBlockMultiple{2, 32, 8, 8};
inline constexpr GemmBlockSpec kBlockBias{2, 16, 4, 8, false, true};
inline constexpr GemmBlockSpec kBlockInt8{2, 16, 4, 4, false, false, 8};
inline constexpr GemmBlockSpec kBlockUint4{2, 16, 4, 8, false, false, 4, true};
inline constexpr GemmBlockSpec kLpbqTransB{2, 16, 4, 8, false, false, 4, false, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqPretransposed{2, 16, 4, 8, true, false, 4, false, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqTransA{2, 16, 4, 8, false, false, 4, false, true, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqTransAAndB{2, 16, 4, 8, true, false, 4, false, true, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqBias{2, 16, 4, 8, false, true, 4, false, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqPretransposedBias{2, 16, 4, 8, true, true, 4, false, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqRank2Bias{2, 16, 4, 8, false, true, 4, false, false, true, false, false, true};
inline constexpr GemmBlockSpec kLpbqRank2ChannelBias{2, 16, 4, 8, false, true, 4, false, false, true, true, false, true};
inline constexpr GemmBlockSpec kLpbqMultiple{2, 32, 8, 8, false, false, 4, false, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqInt8Fallback{2, 16, 4, 4, false, false, 8, false, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqUint4Fallback{2, 16, 4, 8, false, false, 4, true, false, false, false, false, true};
inline constexpr GemmBlockSpec kLpbqMixedFallback{2, 16, 4, 8, false, false, 4, false, false, false, false, true, true};

struct GemmReshapeSpec {
  int64_t M = 4;
  int64_t K = 8;
  int64_t N = 6;
  int64_t trans_a = 0;
  int64_t trans_b = 0;
  bool include_bias = true;
  bool bias_is_initializer = true;
  bool bias_is_overridable_initializer = false;
  bool bias_from_intermediate = false;
  std::optional<std::vector<int64_t>> bias_shape;
};

inline const GemmReshapeSpec kReshapeStaticBias{};
inline const GemmReshapeSpec kReshapeTransB{.trans_b = 1, .bias_shape = std::nullopt};
inline const GemmReshapeSpec kReshapeNativeBias{.bias_from_intermediate = true, .bias_shape = std::nullopt};
inline const GemmReshapeSpec kReshapeNativeRowBias{.M = 1, .bias_from_intermediate = true, .bias_shape = std::nullopt};
inline const GemmReshapeSpec kReshapeDynamicBias{.bias_is_initializer = false, .bias_shape = std::nullopt};
inline const GemmReshapeSpec kReshapeOverridableBias{.bias_is_overridable_initializer = true, .bias_shape = std::nullopt};
inline const GemmReshapeSpec kReshapeTransA{.trans_a = 1, .bias_shape = std::nullopt};
inline const GemmReshapeSpec kReshapeColumnBias{.bias_shape = std::vector<int64_t>{4, 1}};
inline const GemmReshapeSpec kReshapeUnitBias{.bias_shape = std::vector<int64_t>{1, 1}};

struct GemmNativeSpec {
  bool trans_a = false;
  bool trans_b = false;
  bool with_bias = false;
  float abs_tol = 0.05f;
};
inline constexpr GemmNativeSpec kNativeDefault{};
inline constexpr GemmNativeSpec kNativeTransB{false, true, false, 0.09f};
inline constexpr GemmNativeSpec kNativeBias{false, false, true, 0.05f};
inline constexpr GemmNativeSpec kNativeTransA{true, false, false, 0.01f};

}  // namespace onnxruntime::test
