// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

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
                                        const RandomFloatInputSpec& spec) {
  RandomValueGenerator generator(std::optional<RandomValueGenerator::RandomSeedType>{spec.seed});
  return generator.Uniform<float>(shape, spec.min, spec.max);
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
