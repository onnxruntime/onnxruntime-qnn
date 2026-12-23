// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <vector>
#include <optional>
#include <string>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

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

inline GetTestModelFn BuildMeanFp32Model(const MeanSpec& spec) {
  return BuildOpTestCase<float>("Mean_node", "Mean", MakeMeanInputs(spec), {}, {});
}

inline GetTestQDQModelFn<uint8_t> BuildMeanQDQModel(
    const MeanSpec& spec, std::optional<QuantParams<uint8_t>>* observed_output = nullptr) {
  // Preserve independent input-range parameters and CPU-output-derived QDQ.
  const auto build = BuildQDQOpTestCase<uint8_t>("Mean_node", "Mean", MakeMeanInputs(spec), {}, {});
  return [build, observed_output](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    ASSERT_EQ(output_qparams.size(), 1u);
    if (observed_output) *observed_output = output_qparams[0];
    build(builder, output_qparams);
  };
}

inline ProviderOptions MakeMeanProviderOptions(const MeanSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (spec.qdq) options["offload_graph_io_quantization"] = "0";
  return options;
}

inline void AssertMeanGraph(const nlohmann::json& json, const MeanSpec& spec,
                            const std::optional<QuantParams<uint8_t>>& output_qparams = {}) {
  std::vector<std::vector<int64_t>> shapes;
  for (const auto& input : spec.inputs) shapes.push_back(input.shape);
  std::vector<std::string> input_names;
  std::string sum_output;
  ASSERT_NO_FATAL_FAILURE(AssertVariadicAddGraph(json, shapes, spec.output_shape,
                                                 QNN_DATATYPE_FLOAT_32, input_names, sum_output));
  const auto& graph = json.at("graph");
  const nlohmann::json* divide = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == "ElementWiseDivide") {
      ASSERT_EQ(divide, nullptr);
      divide = &node;
    }
  }
  ASSERT_NE(divide, nullptr);
  ASSERT_EQ(divide->at("input_names").size(), 2u);
  ASSERT_EQ(divide->at("output_names").size(), 1u);
  EXPECT_EQ(divide->at("input_names")[0], sum_output);
  const auto& divisor = graph.at("tensors").at(divide->at("input_names")[1].get<std::string>());
  AssertQnnGraphTensor(divisor, {1}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(divisor.at("type"), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(divisor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  // Ordinary tensor dumps omit static bytes; the maintained Component checks
  // the divisor value, and Accuracy still verifies actual numerical results.
  const auto output_name = divide->at("output_names")[0].get<std::string>();
  AssertQnnGraphTensor(graph.at("tensors").at(output_name), spec.output_shape, QNN_DATATYPE_FLOAT_32);
  const auto inputs = MakeMeanInputs(spec);
  for (size_t index = 0; index < input_names.size(); ++index) {
    if (spec.qdq) {
      const auto params = GetTestInputQuantParams<uint8_t>(inputs[index]);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantizedInput(json, input_names[index], shapes[index],
                                                           QNN_DATATYPE_UFIXED_POINT_8, params.scale,
                                                           -static_cast<int32_t>(params.zero_point)));
    } else {
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_names[index], true, shapes[index], QNN_DATATYPE_FLOAT_32));
    }
  }
  if (spec.qdq) {
    ASSERT_TRUE(output_qparams.has_value());
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantizedOutput(json, output_name, spec.output_shape,
                                                          QNN_DATATYPE_UFIXED_POINT_8, output_qparams->scale,
                                                          -static_cast<int32_t>(output_qparams->zero_point)));
  } else {
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, output_name, false, spec.output_shape, QNN_DATATYPE_FLOAT_32));
  }
}

}  // namespace test
}  // namespace onnxruntime
