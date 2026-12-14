// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/variadic_fold_spec.h"

namespace onnxruntime {
namespace test {

struct SimpleSumSpec {
  const char* name;
  size_t input_count;
  bool broadcast;
  bool uint16;
  int opset;
};

// Preserve each legacy input-generation, dtype/domain and opset variant.
inline const std::vector<SimpleSumSpec> kSimpleSumSpecs = {
    {"VariadicOp_Sum_3Inputs_BroadcastMixedRank_U8", 3, true, false, 13},
    {"VariadicOp_Sum_2Inputs", 2, false, false, 17},
    {"VariadicOp_Sum_3Inputs", 3, false, false, 17},
    {"VariadicOp_Sum_3Inputs_U16", 3, false, true, 17},
};

// Common lowering exposed by legacy CPU cases, without CPU numerical parity.
inline const std::vector<SimpleFoldSpec> kSimpleSumFoldSpecs = {
    {"VariadicOp_Sum_3Inputs", "Sum", 3, false, false},
    {"VariadicOp_Sum_2Inputs", "Sum", 2, false, false},
    {"VariadicOp_Sum_3Inputs_BroadcastMixedRank", "Sum", 3, true, false},
};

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

template <typename QType>
inline GetTestModelFn BuildSimpleSumSessionModel(const SimpleSumSpec& spec) {
  auto f32 = BuildSimpleSumF32(spec);
  auto qdq = BuildSimpleSumQDQ<QType>(spec);
  return [f32, qdq, opset = spec.opset](ModelTestBuilder& builder) {
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, f32, opset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model->model_data, "sum_snapshot_f32", model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::vector<QuantParams<QType>> params{GetDataQuantParams<QType>(
        gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
    qdq(builder, params);
  };
}

}  // namespace test
}  // namespace onnxruntime
