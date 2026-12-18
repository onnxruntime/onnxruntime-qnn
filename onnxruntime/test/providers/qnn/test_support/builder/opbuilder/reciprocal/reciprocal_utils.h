// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <vector>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reciprocal/reciprocal_specs.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeReciprocalInputs(const ReciprocalSpec& spec) {
  std::vector<TestInputDef<float>> inputs;
  for (const auto& input : spec.inputs) {
    if (input.random) {
      inputs.emplace_back(input.shape, input.initializer, input.minimum, input.maximum);
    } else {
      size_t count = 1;
      for (auto dim : input.shape) count *= static_cast<size_t>(dim);
      inputs.emplace_back(input.shape, input.initializer,
                          input.values.empty() ? GetFloatDataInRange(input.minimum, input.maximum, count) : input.values);
    }
  }
  return inputs;
}

inline ProviderOptions MakeReciprocalProviderOptions(const ReciprocalSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "u8") options["offload_graph_io_quantization"] = "0";
  return options;
}

inline GetTestModelFn BuildReciprocalFp32Model(const ReciprocalSpec& spec) {
  return BuildOpTestCase<float>("Reciprocal_node", "Reciprocal", MakeReciprocalInputs(spec), {}, {});
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReciprocalQDQModel(const ReciprocalSpec& spec) {
  return BuildQDQOpTestCase<QType>("Reciprocal_node", "Reciprocal", MakeReciprocalInputs(spec), {}, {},
                                   kOnnxDomain, std::string(spec.mode) == "u16");
}

inline GetTestModelFn BuildReciprocalFp16Model(const ReciprocalSpec& spec) {
  const auto input = MakeReciprocalInputs(spec)[0];
  return BuildOpTestCase<Ort::Float16_t>("Reciprocal_node", "Reciprocal", {ConvertToFP16InputDef(input)}, {}, {});
}

template <typename QType>
inline void AssertReciprocalOutputQuantization(const nlohmann::json& graph, const ReciprocalSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildReciprocalFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  AssertQnnGraphScaleZeroPoint(graph.at("graph").at("tensors").at("qdq_out_q_out"), params.scale, params.zero_point);
}

inline void AssertReciprocalGraph(const nlohmann::json& graph, const ReciprocalSpec& spec) {
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  const nlohmann::json* divide = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") == "ElementWiseDivide") {
      ASSERT_EQ(divide, nullptr);
      divide = &node;
    }
  }
  ASSERT_NE(divide, nullptr);
  ASSERT_EQ(divide->at("input_names").size(), 2u);
  ASSERT_EQ(divide->at("output_names").size(), 1u);
  const auto numerator_name = divide->at("input_names")[0].get<std::string>();
  const auto denominator_name = divide->at("input_names")[1].get<std::string>();
  const auto output_name = divide->at("output_names")[0].get<std::string>();
  const auto& numerator = tensors.at(numerator_name);
  const auto& denominator = tensors.at(denominator_name);
  const auto dtype = std::string(spec.mode) == "u8"        ? QNN_DATATYPE_UFIXED_POINT_8
                     : std::string(spec.mode) == "float16" ? QNN_DATATYPE_FLOAT_16
                                                           : QNN_DATATYPE_FLOAT_32;
  AssertQnnGraphTensor(numerator, {1}, dtype);
  EXPECT_EQ(numerator.at("type"), QNN_TENSOR_TYPE_STATIC);
  AssertQnnGraphTensor(denominator, spec.inputs[0].shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), spec.output_shape, dtype);
  AssertQnnGraphQuantParamsEqual(numerator, denominator);
  if (std::string(spec.mode) == "u8") {
    EXPECT_EQ(denominator_name, "qdq_in0_q_out");
    EXPECT_EQ(output_name, "qdq_out_q_out");
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {denominator_name});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {output_name}, {"qdq_out_dq_out"});
    EXPECT_EQ(nodes.size(), 3u);
  } else {
    EXPECT_EQ(denominator_name, "input_defs_1_0");
    EXPECT_EQ(output_name, "Y");
    EXPECT_EQ(nodes.size(), 1u);
  }
  {
    const std::string mode = spec.mode;
    const auto inputs = MakeReciprocalInputs(spec);
    if (mode == "fp64" || mode == "float32" || mode == "float16") return;
    const auto& tensors = graph.at("graph").at("tensors");
    for (size_t i = 0; i < inputs.size(); ++i) {
      const std::string name = mode == "convert_u16" ? (i == 0 ? "input0_u8_q_out" : "input1_u16_q_out")
                                                     : "qdq_in" + std::to_string(i) + "_q_out";
      if (mode == "u16" || (mode == "mixed_inputs" && i == 1) || (mode == "convert_u16" && i == 1)) {
        const auto params = GetTestInputQuantParams<uint16_t>(inputs[i]);
        AssertQnnGraphScaleZeroPoint(tensors.at(name), params.scale, params.zero_point);
      } else if (mode == "mixed_signed" && i == 1) {
        const auto params = GetTestInputQuantParams<int8_t>(inputs[i]);
        AssertQnnGraphScaleZeroPoint(tensors.at(name), params.scale, params.zero_point);
      } else {
        const auto params = GetTestInputQuantParams<uint8_t>(inputs[i]);
        AssertQnnGraphScaleZeroPoint(tensors.at(name), params.scale, params.zero_point);
      }
    }
    if (mode == "mixed_signed") return;  // The Add and its output QDQ remain on CPU.
    if (mode == "u16" || mode == "convert_u16" || mode == "mixed_inputs" || mode == "mixed_output") {
      AssertReciprocalOutputQuantization<uint16_t>(graph, spec);
    } else {
      AssertReciprocalOutputQuantization<uint8_t>(graph, spec);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime
