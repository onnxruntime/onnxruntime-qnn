// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <numeric>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/averagepool_specs.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime {
namespace test {

inline TestInputDef<float> MakeAveragePoolInput(const AveragePoolSpec& spec) {
  if (spec.use_random_input) {
    auto input = TestInputDef<float>(spec.input_shape, false,
                                     MakeRandomFloatInput(spec.input_shape, {spec.input_min, spec.input_max, 2345}));
    input.OverrideValueRange(spec.input_min, spec.input_max);
    return input;
  }
  if (!spec.input_data.empty()) return TestInputDef<float>(spec.input_shape, false, spec.input_data);
  const int64_t count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
  return TestInputDef<float>(spec.input_shape, false, GetFloatDataInRange(spec.input_min, spec.input_max, count));
}

}  // namespace test
}  // namespace onnxruntime
