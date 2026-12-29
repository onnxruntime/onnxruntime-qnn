// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_specs.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeMeanInputs(const MeanSpec& spec) {
  std::vector<TestInputDef<float>> inputs;
  for (const auto& input : spec.inputs) {
    inputs.emplace_back(input.shape, false,
                        input.data.empty()
                            ? GetFloatDataInRange(input.range_min, input.range_max,
                                                  SizeFromDimension(input.shape, 0))
                            : input.data);
  }
  return inputs;
}

inline GetTestModelFn BuildMeanF32(const MeanSpec& spec) {
  return BuildOpTestCase<float>("Mean_node", "Mean", MakeMeanInputs(spec), {}, {});
}

inline GetTestQDQModelFn<uint8_t> BuildMeanQDQ(const MeanSpec& spec) {
  // Preserve independent input-range parameters and CPU-output-derived QDQ.
  return BuildQDQOpTestCase<uint8_t>("Mean_node", "Mean", MakeMeanInputs(spec), {}, {});
}

inline ProviderOptions MeanProviderOptions(const MeanSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (spec.qdq) options["offload_graph_io_quantization"] = "0";
  return options;
}

}  // namespace test
}  // namespace onnxruntime
