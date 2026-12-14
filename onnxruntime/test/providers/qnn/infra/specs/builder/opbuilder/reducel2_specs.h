// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "onnxruntime_c_api.h"
#include "test/providers/qnn/infra/reduce_test_utils.h"

namespace onnxruntime {
namespace test {

struct ReduceL2Spec {
  const char* name;
  ONNXTensorElementDataType qdq_dtype;
  std::vector<int64_t> input_shape;
  bool random_input;
  float minimum;
  float maximum;
  std::vector<int64_t> axes;
  bool keepdims;
  int opset;
  bool use_ms_domain_qdq;
};

// Exact legacy identities, including distinct opsets, dtype and keepdims profiles.
inline const std::vector<ReduceL2Spec> kReduceL2FloatSpecs{
    {"ReduceL2Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, false},
    {"ReduceL2Opset13", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 13, false},
};
inline const std::vector<ReduceL2Spec> kReduceL2QDQSpecs{
    {"ReduceL2U8Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, false},
    {"ReduceL2S8Opset13", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {3, 3}, false, -10.0f, 20.0f, {0, 1}, true, 13, false},
    {"ReduceL2U8Opset13_NoKeepDims", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {3, 3}, false, -10.0f, 10.0f, {1}, false, 13, false},
    {"ReduceL2U16Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, true},
};

inline std::vector<int64_t> ReduceL2OutputShape(const ReduceL2Spec& spec) {
  std::vector<int64_t> output;
  for (size_t index = 0; index < spec.input_shape.size(); ++index) {
    bool reduced = false;
    for (auto axis : spec.axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
      if (axis == static_cast<int64_t>(index)) reduced = true;
    }
    if (!reduced)
      output.push_back(spec.input_shape[index]);
    else if (spec.keepdims)
      output.push_back(1);
  }
  return output;
}

inline TestInputDef<float> MakeReduceL2InputDef(const ReduceL2Spec& spec) {
  if (spec.random_input) return TestInputDef<float>(spec.input_shape, false, spec.minimum, spec.maximum);
  const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
  return TestInputDef<float>(spec.input_shape, false, GetFloatDataInRange(spec.minimum, spec.maximum, static_cast<size_t>(count)));
}

inline GetTestModelFn BuildReduceL2Float(const ReduceL2Spec& spec) {
  return BuildReduceOpTestCase<float>("ReduceL2", MakeReduceL2InputDef(spec), ReduceOpHasAxesInput("ReduceL2", spec.opset),
                                      spec.axes, spec.keepdims, false);
}

// Same CPU reference and quantization derivation used by TestQDQModelAccuracy.
template <typename QType>
inline std::vector<QuantParams<QType>> GetReduceL2OutputQuantParams(const ReduceL2Spec& spec) {
  ModelTestBuilder builder;
  BuildReduceL2Float(spec)(builder);
  const std::unordered_map<std::string, int> versions{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : versions) {
    auto* entry = builder.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  builder.model_.SerializeToString(&model_data);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model_data, "ReduceL2_reference", builder.feeds_, outputs);
  if (outputs.size() != 1u) throw std::runtime_error("ReduceL2 reference must have one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("ReduceL2 reference must be float32");
  const float* data = outputs[0].GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_float_reference", nlohmann::json(std::vector<float>(data, data + info.GetElementCount())).dump());
  return {GetDataQuantParams<QType>(gsl::span<const float>(data, info.GetElementCount()))};
}

template <typename QType>
inline GetTestModelFn BuildReduceL2QDQ(const ReduceL2Spec& spec, std::vector<QuantParams<QType>> output_params) {
  auto build = BuildQDQReduceOpTestCase<QType>("ReduceL2", MakeReduceL2InputDef(spec), ReduceOpHasAxesInput("ReduceL2", spec.opset),
                                               spec.axes, spec.keepdims, false, spec.use_ms_domain_qdq);
  return [build = std::move(build), output_params = std::move(output_params)](ModelTestBuilder& builder) mutable {
    build(builder, output_params);
  };
}

inline GetTestModelFn BuildReduceL2SharedAxes() {
  return [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("A", {2, 2}, {3.0f, 4.0f, 5.0f, 12.0f});
    builder.MakeInput<float>("B", {2, 2}, {8.0f, 15.0f, 7.0f, 24.0f});
    builder.MakeInitializer<int64_t>("axes", {1}, {1});
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", int64_t{0}), MakeAttribute("noop_with_empty_axes", int64_t{0})};
    builder.AddNode("reduce_A", "ReduceL2", {"A", "axes"}, {"norm_A"}, "", attrs);
    builder.AddNode("reduce_B", "ReduceL2", {"B", "axes"}, {"norm_B"}, "", attrs);
    builder.AddNode("add", "Add", {"norm_A", "norm_B"}, {"output"});
    builder.MakeOutput("output");
    // The ONNX initializer is shared; each builder may materialize its own QNN axes parameter.
    ASSERT_EQ(builder.graph_->initializer_size(), 1);
    EXPECT_EQ(builder.graph_->initializer(0).name(), "axes");
    ASSERT_EQ(builder.graph_->node_size(), 3);
    EXPECT_EQ(builder.graph_->node(0).input(1), "axes");
    EXPECT_EQ(builder.graph_->node(1).input(1), "axes");
    EXPECT_EQ(builder.graph_->node(0).input(0), "A");
    EXPECT_EQ(builder.graph_->node(1).input(0), "B");
  };
}

}  // namespace test
}  // namespace onnxruntime
