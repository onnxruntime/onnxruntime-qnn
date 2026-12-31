// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_specs.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeSimpleSumInputs(const SimpleSumSpec& spec) {
  if (spec.broadcast) {
    return {TestInputDef<float>({2, 3, 4}, false, GetFloatDataInRange(-10.0f, 10.0f, 24)),
            TestInputDef<float>({4}, false, GetFloatDataInRange(-10.0f, 10.0f, 4)),
            TestInputDef<float>({3, 1}, false, GetFloatDataInRange(-10.0f, 10.0f, 3))};
  }
  // Consume one stream in input-index order and preserve the declared QDQ range.
  const std::vector<int64_t> shape{1, 2, 2, 2};
  const RandomFloatInputSpec sampling{-10.0f, 10.0f, 2345};
  std::vector<TestInputDef<float>> inputs;
  uint64_t offset = 0;
  for (size_t i = 0; i < spec.input_count; ++i) {
    auto values = MakeRandomFloatInput(shape, sampling, offset);
    offset += values.size();
    inputs.emplace_back(shape, false, std::move(values));
    inputs.back().OverrideValueRange(sampling.min, sampling.max);
  }
  return inputs;
}

inline GetTestModelFn BuildSimpleSumF32(const SimpleSumSpec& spec) {
  return BuildOpTestCase<float>("Sum_node", "Sum", MakeSimpleSumInputs(spec), {}, {});
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildSimpleSumQDQ(const SimpleSumSpec& spec) {
  return BuildQDQOpTestCase<QType>("Sum_node", "Sum", MakeSimpleSumInputs(spec), {}, {},
                                   kOnnxDomain, spec.uint16);
}

inline ProviderOptions SimpleSumProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

}  // namespace test
}  // namespace onnxruntime
