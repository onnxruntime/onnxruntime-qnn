// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace qnn {

constexpr size_t kUnaryLut8BitSize = 256;

// Quantizes `value` into the range of a fixed-point type. QNN encoding: real = scale * (q + offset).
// Round-half-to-even (default FP environment), then clamp.
//
// NaN maps to the zero-point (q = -offset, clamped). ONNX does not define Q(NaN): QuantizeLinear specifies rounding and
// saturation for finite values only, and the ORT CPU EP's NaN-to-integer conversion is platform-dependent. Ops such as
// Acos (|x| > 1) and Acosh (x < 1) return NaN outside their domain, so any out-of-domain table entry is conformant; the
// zero-point is a deterministic choice. +/-Inf (e.g. Atanh at +/-1) saturates to the range limits through the clamp.
inline int32_t QuantizeClamped(double value, float scale, int32_t offset, int32_t q_min, int32_t q_max) {
  if (std::isnan(value)) {
    return std::clamp(-offset, q_min, q_max);
  }
  const double q = std::nearbyint(value / static_cast<double>(scale)) - static_cast<double>(offset);
  return static_cast<int32_t>(std::clamp(q, static_cast<double>(q_min), static_cast<double>(q_max)));
}

// Builds the 256-entry lookup table for an 8-bit per-tensor QDQ unit of a unary elementwise op `fn` (double -> double):
// T[k] = Q(fn(DQ(code = k - index_bias))).
// Entry k is indexed by the biased code in [0, 255] (unsigned: code, signed: code + 128).
// Returns raw bytes (uint8 for unsigned, the int8 bit pattern for signed).
template <typename UnaryFn>
inline std::vector<uint8_t> BuildUnaryLut8Bit(UnaryFn fn, float in_scale, int32_t in_offset,
                                              float out_scale, int32_t out_offset, bool is_signed) {
  const int32_t q_min = is_signed ? -128 : 0;
  const int32_t q_max = is_signed ? 127 : 255;
  const int32_t index_bias = is_signed ? 128 : 0;

  std::vector<uint8_t> table(kUnaryLut8BitSize);
  for (size_t k = 0; k < kUnaryLut8BitSize; ++k) {
    const int32_t code = static_cast<int32_t>(k) - index_bias;
    // Dequantize in float, as the DequantizeLinear kernel does: in double, scale * 255 can land a few ULP outside a
    // domain boundary such as 1.0 for a [-1, 0] range, turning an endpoint like acos(-1) = pi into NaN.
    const float x = in_scale * static_cast<float>(code + in_offset);
    const double y = fn(static_cast<double>(x));
    const int32_t q = QuantizeClamped(y, out_scale, out_offset, q_min, q_max);
    table[k] = is_signed ? static_cast<uint8_t>(static_cast<int8_t>(q)) : static_cast<uint8_t>(q);
  }
  return table;
}

}  // namespace qnn
}  // namespace onnxruntime
