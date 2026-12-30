// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/mul_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeMulInputs(const MulSpec& spec) {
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

inline ProviderOptions MakeMulProviderOptions() {
  ProviderOptions options{{"backend_type", "htp"}};
  options["offload_graph_io_quantization"] = "0";
  return options;
}

inline GetTestModelFn BuildMulFp32Model(const MulSpec& spec) {
  return BuildOpTestCase<float>("Mul_node", "Mul", MakeMulInputs(spec), {}, {});
}

template <typename Input0QType, typename Input1QType, typename OutputQType>
inline GetTestQDQModelFn<OutputQType> BuildMulQDQMixedModel(const MulSpec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<OutputQType>>& output_params) {
    const auto inputs = MakeMulInputs(spec);
    MakeTestInput<float>(builder, "input0", inputs[0]);
    const auto p0 = GetTestInputQuantParams<Input0QType>(inputs[0]);
    const auto lhs = AddQDQNodePair<Input0QType>(builder, "qdq_in0", "input0", p0.scale, p0.zero_point);
    MakeTestInput<float>(builder, "input1", inputs[1]);
    const auto p1 = GetTestInputQuantParams<Input1QType>(inputs[1]);
    const auto rhs = AddQDQNodePair<Input1QType>(builder, "qdq_in1", "input1", p1.scale, p1.zero_point);
    builder.AddNode("Mul", "Mul", {lhs, rhs}, {"Y"}, kOnnxDomain);
    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "Y",
                                                       output_params[0].scale, output_params[0].zero_point);
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildMulQDQModel(const MulSpec& spec) {
  if constexpr (std::is_same_v<QType, uint16_t>) {
    if (std::string(spec.mode) == "mixed_inputs") return BuildMulQDQMixedModel<uint8_t, uint16_t, QType>(spec);
    if (std::string(spec.mode) == "mixed_output") return BuildMulQDQMixedModel<uint8_t, uint8_t, QType>(spec);
  }
  return BuildQDQOpTestCase<QType>("Mul_node", "Mul", MakeMulInputs(spec), {}, {},
                                   kOnnxDomain, std::string(spec.mode) == "u16");
}

template <typename QType>
inline void AssertMulOutputQuantization(const nlohmann::json& graph, const MulSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildMulFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  const auto& tensors = graph.at("graph").at("tensors");
  AssertQnnGraphScaleZeroPoint(tensors.at("qdq_out_q_out"), params.scale, params.zero_point);
  if (std::string_view(spec.mode) == "mixed_output") {
    // Preserve the declared U16 output's encoded interval in 255 U8 steps.
    // 65535 / 255 is 257; adding 128 before division rounds to the nearest integer.
    AssertQnnGraphScaleZeroPoint(tensors.at("qdq_out_q_out_native"), params.scale * 257.0f,
                                 (static_cast<int32_t>(params.zero_point) + 128) / 257);
  }
}

inline void AssertMulGraph(const nlohmann::json& graph, const MulSpec& spec) {
  if (std::string(spec.name) == "BinaryOp_Mul4D") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseMultiply", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "BinaryOp_Mul4D_U16") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseMultiply", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "Mul_U8_U16_MixedInputs") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 5u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseMultiply", {"qdq_in0_q_out_convert", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Convert", {"qdq_in0_q_out"}, {"qdq_in0_q_out_convert"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out_convert"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
  } else if (std::string(spec.name) == "Mul_U8U8_U16Out_Mixed") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 5u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseMultiply", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out_native"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphNodeByOutput(graph, "Convert", {"qdq_out_q_out_native"}, {"qdq_out_q_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out_native"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
  } else {
    FAIL() << "Unknown Mul scenario " << spec.name;
  }
  const std::string mode = spec.mode;
  const auto inputs = MakeMulInputs(spec);
  const auto& tensors = graph.at("graph").at("tensors");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string name = "qdq_in" + std::to_string(i) + "_q_out";
    if (mode == "u16" || (mode == "mixed_inputs" && i == 1)) {
      const auto params = GetTestInputQuantParams<uint16_t>(inputs[i]);
      AssertQnnGraphScaleZeroPoint(tensors.at(name), params.scale, params.zero_point);
    } else {
      const auto params = GetTestInputQuantParams<uint8_t>(inputs[i]);
      AssertQnnGraphScaleZeroPoint(tensors.at(name), params.scale, params.zero_point);
    }
  }
  if (mode == "mixed_inputs") {
    // Widening the first input preserves its encoded interval with 257 U16 steps per U8 step.
    const auto params = GetTestInputQuantParams<uint8_t>(inputs[0]);
    AssertQnnGraphScaleZeroPoint(tensors.at("qdq_in0_q_out_convert"), params.scale / 257.0f,
                                 static_cast<int32_t>(params.zero_point) * 257);
  }
  if (mode == "u16" || mode == "mixed_inputs" || mode == "mixed_output") {
    AssertMulOutputQuantization<uint16_t>(graph, spec);
  } else {
    AssertMulOutputQuantization<uint8_t>(graph, spec);
  }
}

}  // namespace test
}  // namespace onnxruntime
