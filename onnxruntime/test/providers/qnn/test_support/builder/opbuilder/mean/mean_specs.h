// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

struct MeanInputSpec {
  std::vector<int64_t> shape;
  std::vector<float> data;
  // Empty data selects the legacy GetFloatDataInRange sequence, not random data.
  float range_min = 0.0f;
  float range_max = 0.0f;
};

struct MeanSpec {
  const char* name;
  bool qdq;
  bool enhancement;
  std::vector<MeanInputSpec> inputs;
  std::vector<int64_t> output_shape;
  int opset = 13;
};

// The first four scenarios map 1:1 to QnnHTPBackendTests.Mean_*.
inline const std::vector<MeanSpec> kMeanSpecs = {
    {"Mean_TwoInputs", false, false, {{{4}, {1.0f, 2.0f, 3.0f, 4.0f}}, {{4}, {5.0f, 6.0f, 7.0f, 8.0f}}}, {4}},
    {"Mean_FourInputs", false, false, {{{4}, {1.0f, 1.0f, 1.0f, 1.0f}}, {{4}, {2.0f, 2.0f, 2.0f, 2.0f}}, {{4}, {3.0f, 3.0f, 3.0f, 3.0f}}, {{4}, {4.0f, 4.0f, 4.0f, 4.0f}}}, {4}},
    {"Mean_TwoInputs_QU8", true, false, {{{1, 2, 2}, {}, 0.0f, 10.0f}, {{1, 2, 2}, {}, 10.0f, 20.0f}}, {1, 2, 2}},
    {"Mean_FourInputs_QU8", true, false, {{{1, 2, 2}, {}, 0.0f, 10.0f}, {{1, 2, 2}, {}, 10.0f, 20.0f}, {{1, 2, 2}, {}, 20.0f, 30.0f}, {{1, 2, 2}, {}, 30.0f, 40.0f}}, {1, 2, 2}},
    // Enhancement: exercise multidirectional broadcasting with nonconstant outputs.
    {"Mean_TwoInputs_Broadcast_F32", false, true, {{{2, 1}, {-2.0f, 4.0f}}, {{1, 3}, {1.0f, 3.0f, 5.0f}}}, {2, 3}},
};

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

inline GetTestModelFn BuildMeanSessionModel(const MeanSpec& spec) {
  if (!spec.qdq) return BuildMeanF32(spec);
  auto build_f32 = BuildMeanF32(spec);
  auto build_qdq = BuildMeanQDQ(spec);
  return [build_f32, build_qdq, opset = spec.opset](ModelTestBuilder& builder) {
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, build_f32, opset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model->model_data, "mean_snapshot_f32", model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::vector<QuantParams<uint8_t>> output_qparams{
        GetDataQuantParams<uint8_t>(
            gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
    build_qdq(builder, output_qparams);
  };
}

}  // namespace test
}  // namespace onnxruntime
