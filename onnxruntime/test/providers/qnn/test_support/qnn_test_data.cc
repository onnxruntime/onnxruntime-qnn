// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cmath>
#include <functional>
#include <numeric>
#include <random>

#include "test/providers/qnn/test_support/qnn_test_data.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
QnnTestQparams ToTestQparams(const QuantParams<QType>& params) {
  return {params.scale, static_cast<uint32_t>(params.zero_point)};
}

}  // namespace

std::vector<float> MakeRandomFloatInput(const std::vector<int64_t>& shape,
                                        const RandomFloatInputSpec& spec,
                                        uint64_t sample_offset) {
  const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{});
  std::vector<float> values(static_cast<size_t>(count));
  std::mt19937 rng(spec.seed);
  rng.discard(sample_offset);
  for (float& value : values) {
    // Define the integer-to-float mapping instead of letting the standard
    // library choose a distribution. FMA gives the range mapping one rounding.
    const auto bits = static_cast<uint32_t>(rng()) >> 8;
    const float unit = static_cast<float>(bits) * 0x1p-24f;
    value = std::fma(unit, spec.max - spec.min, spec.min);
  }
  return values;
}

QnnTestQparams ComputeTestQparams(float min, float max, QnnTestQuantType type, bool symmetric) {
  return type == QnnTestQuantType::UInt16
             ? ToTestQparams(QuantParams<uint16_t>::Compute(min, max, symmetric))
             : ToTestQparams(QuantParams<uint8_t>::Compute(min, max, symmetric));
}

QnnTestQparams ComputeTestQparams(const std::vector<float>& values, QnnTestQuantType type, bool symmetric) {
  const gsl::span<const float> data(values.data(), values.size());
  return type == QnnTestQuantType::UInt16
             ? ToTestQparams(GetDataQuantParams<uint16_t>(data, symmetric))
             : ToTestQparams(GetDataQuantParams<uint8_t>(data, symmetric));
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
