// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <vector>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/pow_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakePowInputs(const PowSpec& spec) {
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

inline ProviderOptions MakePowProviderOptions(const PowSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  QNN_TEST_UNUSED_PARAMETER(spec);
  options["offload_graph_io_quantization"] = "0";
  return options;
}

inline GetTestModelFn BuildPowFp32Model(const PowSpec& spec) {
  return BuildOpTestCase<float>("Pow_node", "Pow", MakePowInputs(spec), {}, {});
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildPowQDQModel(const PowSpec& spec) {
  return BuildQDQOpTestCase<QType>("Pow_node", "Pow", MakePowInputs(spec), {}, {},
                                   kOnnxDomain, std::string(spec.mode) == "u16");
}

template <typename QType>
inline void AssertPowOutputQuantization(const nlohmann::json& graph, const PowSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildPowFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  AssertQnnGraphScaleZeroPoint(graph.at("graph").at("tensors").at("qdq_out_q_out"), params.scale, params.zero_point);
}

inline void AssertPowGraph(const nlohmann::json& graph, const PowSpec& spec) {
  if (std::string(spec.name) == "BinaryOp_Pow") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    for (const auto* name : {"qdq_in0_q_out", "qdq_in1_q_out", "qdq_out_q_out"}) {
      AssertQnnGraphTensor(graph.at("graph").at("tensors").at(name), spec.output_shape, QNN_DATATYPE_UFIXED_POINT_8);
    }
    AssertQnnGraphNodeByOutput(graph, "ElementWisePower", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
  } else {
    FAIL() << "Unknown Pow scenario " << spec.name;
  }
  const auto inputs = MakePowInputs(spec);
  const auto& tensors = graph.at("graph").at("tensors");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = tensors.at("qdq_in" + std::to_string(i) + "_q_out");
    const auto input_params = GetTestInputQuantParams<uint8_t>(inputs[i]);
    AssertQnnGraphScaleZeroPoint(tensor, input_params.scale, input_params.zero_point);
  }
  AssertPowOutputQuantization<uint8_t>(graph, spec);
}

}  // namespace test
}  // namespace onnxruntime
