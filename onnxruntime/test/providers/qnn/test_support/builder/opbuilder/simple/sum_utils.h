// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_specs.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeSimpleSumInputs(const SimpleSumSpec& spec) {
  if (spec.broadcast) {
    return {TestInputDef<float>({2, 3, 4}, false, GetFloatDataInRange(-10.0f, 10.0f, 24)),
            TestInputDef<float>({4}, false, GetFloatDataInRange(-10.0f, 10.0f, 4)),
            TestInputDef<float>({3, 1}, false, GetFloatDataInRange(-10.0f, 10.0f, 3))};
  }
  // Keep RandomData rather than substituting interpolated or fixed inputs.
  // Each ModelTestBuilder consumes draws in input-index order, as in legacy.
  return std::vector<TestInputDef<float>>(spec.input_count,
                                          TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f));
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
