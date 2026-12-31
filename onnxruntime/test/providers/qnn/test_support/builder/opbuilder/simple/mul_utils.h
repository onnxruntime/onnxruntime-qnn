// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/binary_qdq_utils.h"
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
inline void MakeMulReferenceOutputQuantParams(const MulSpec& spec, QuantParams<QType>& params) {
  std::unique_ptr<ModelAndBuilder> model;
  ASSERT_NO_FATAL_FAILURE(CreateModelInMemory(model, BuildMulFp32Model(spec), spec.opset));
  std::vector<Ort::Value> outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs));
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}

inline void AssertMulGraphProducerInputs(const nlohmann::json& graph, const std::string& output,
                                         const char* type, size_t input_count, std::vector<std::string>& inputs) {
  const nlohmann::json* producer = nullptr;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("output_names") == nlohmann::json::array({output})) {
      ASSERT_EQ(producer, nullptr) << "Duplicate producer for " << output;
      producer = &node;
    }
  }
  ASSERT_NE(producer, nullptr) << "Missing producer for " << output;
  ASSERT_EQ(producer->at("type"), type) << "Producer of " << output;
  const auto& edges = producer->at("input_names");
  ASSERT_EQ(edges.size(), input_count) << "Inputs of " << type << " producing " << output;
  inputs = edges.get<std::vector<std::string>>();
}

template <typename QType>
inline void AssertMulQuantizedInput(const nlohmann::json& graph, const char* input, const std::string& quantized,
                                    const std::vector<int64_t>& shape, const QuantParams<QType>& params) {
  constexpr auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto& tensors = graph.at("graph").at("tensors");
  AssertQnnGraphNodeByOutput(graph, QNN_OP_QUANTIZE, {input}, {quantized});
  AssertQnnGraphTensor(tensors.at(input), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(quantized), shape, dtype);
  AssertQnnGraphScaleZeroPoint(tensors.at(quantized), params.scale, params.zero_point);
}

inline void AssertMulMixedDequantize(const nlohmann::json& graph, const std::vector<int64_t>& shape,
                                     const QuantParams<uint16_t>& params, std::string& quantized_output) {
  // Start at the model output. Only intermediate tensor names come from the dump.
  const std::string output = "qdq_out_dq_out";
  const auto& tensors = graph.at("graph").at("tensors");
  std::vector<std::string> inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, output, QNN_OP_DEQUANTIZE, 1u, inputs));
  quantized_output = inputs.front();
  AssertQnnGraphTensor(tensors.at(output), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(quantized_output), shape, QNN_DATATYPE_UFIXED_POINT_16);
  AssertQnnGraphScaleZeroPoint(tensors.at(quantized_output), params.scale, params.zero_point);
}

inline void AssertMulInputConvertGraph(const nlohmann::json& graph, const MulSpec& spec,
                                       const QuantParams<uint8_t>& lhs_params, const QuantParams<uint16_t>& rhs_params,
                                       const QuantParams<uint16_t>& output_params) {
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 5u);
  std::string mul_output;
  ASSERT_NO_FATAL_FAILURE(AssertMulMixedDequantize(graph, spec.output_shape, output_params, mul_output));

  std::vector<std::string> mul_inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, mul_output, QNN_OP_ELEMENT_WISE_MULTIPLY, 2u, mul_inputs));

  std::vector<std::string> convert_inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, mul_inputs[0], QNN_OP_CONVERT, 1u, convert_inputs));
  AssertMulQuantizedInput(graph, "input0", convert_inputs.front(), spec.inputs[0].shape, lhs_params);
  const auto& converted_lhs = graph.at("graph").at("tensors").at(mul_inputs[0]);
  AssertQnnGraphTensor(converted_lhs, spec.inputs[0].shape, QNN_DATATYPE_UFIXED_POINT_16);
  // Widening the first input preserves its encoded interval with 257 U16 steps per U8 step.
  AssertQnnGraphScaleZeroPoint(converted_lhs, lhs_params.scale / 257.0f,
                               static_cast<int32_t>(lhs_params.zero_point) * 257);
  AssertMulQuantizedInput(graph, "input1", mul_inputs[1], spec.inputs[1].shape, rhs_params);
}

inline void AssertMulOutputConvertGraph(const nlohmann::json& graph, const MulSpec& spec,
                                        const QuantParams<uint8_t>& lhs_params, const QuantParams<uint8_t>& rhs_params,
                                        const QuantParams<uint16_t>& output_params) {
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 5u);
  std::string converted_output;
  ASSERT_NO_FATAL_FAILURE(AssertMulMixedDequantize(graph, spec.output_shape, output_params, converted_output));

  std::vector<std::string> convert_inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, converted_output, QNN_OP_CONVERT, 1u, convert_inputs));
  const auto& mul_output = convert_inputs.front();
  const auto& native_output = graph.at("graph").at("tensors").at(mul_output);
  AssertQnnGraphTensor(native_output, spec.output_shape, QNN_DATATYPE_UFIXED_POINT_8);
  // Preserve the U16 output's encoded interval in 255 U8 steps, rounding the zero-point.
  AssertQnnGraphScaleZeroPoint(native_output, output_params.scale * 257.0f,
                               (static_cast<int32_t>(output_params.zero_point) + 128) / 257);

  std::vector<std::string> mul_inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, mul_output, QNN_OP_ELEMENT_WISE_MULTIPLY, 2u, mul_inputs));
  AssertMulQuantizedInput(graph, "input0", mul_inputs[0], spec.inputs[0].shape, lhs_params);
  AssertMulQuantizedInput(graph, "input1", mul_inputs[1], spec.inputs[1].shape, rhs_params);
}

template <typename QType>
inline void AssertMulUniformQDQGraph(const nlohmann::json& graph, const MulSpec& spec,
                                     const std::vector<TestInputDef<float>>& inputs) {
  constexpr auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertBinaryQDQGraph(graph, QNN_OP_ELEMENT_WISE_MULTIPLY,
                                               spec.inputs[0].shape, spec.inputs[1].shape, spec.output_shape, dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  const auto lhs_params = GetTestInputQuantParams<QType>(inputs[0]);
  const auto rhs_params = GetTestInputQuantParams<QType>(inputs[1]);
  AssertQnnGraphScaleZeroPoint(tensors.at("qdq_in0_q_out"), lhs_params.scale, lhs_params.zero_point);
  AssertQnnGraphScaleZeroPoint(tensors.at("qdq_in1_q_out"), rhs_params.scale, rhs_params.zero_point);
  QuantParams<QType> output_params{};
  ASSERT_NO_FATAL_FAILURE(MakeMulReferenceOutputQuantParams(spec, output_params));
  AssertQnnGraphScaleZeroPoint(tensors.at("qdq_out_q_out"), output_params.scale, output_params.zero_point);
}

inline void AssertMulGraph(const nlohmann::json& graph, const MulSpec& spec) {
  ASSERT_EQ(spec.inputs.size(), 2u);
  const auto inputs = MakeMulInputs(spec);
  const std::string_view mode = spec.mode;
  if (mode == "u8") {
    AssertMulUniformQDQGraph<uint8_t>(graph, spec, inputs);
  } else if (mode == "u16") {
    AssertMulUniformQDQGraph<uint16_t>(graph, spec, inputs);
  } else if (mode == "mixed_inputs" || mode == "mixed_output") {
    QuantParams<uint16_t> output_params{};
    ASSERT_NO_FATAL_FAILURE(MakeMulReferenceOutputQuantParams(spec, output_params));
    const auto lhs_params = GetTestInputQuantParams<uint8_t>(inputs[0]);
    if (mode == "mixed_inputs") {
      AssertMulInputConvertGraph(graph, spec, lhs_params, GetTestInputQuantParams<uint16_t>(inputs[1]), output_params);
    } else {
      AssertMulOutputConvertGraph(graph, spec, lhs_params, GetTestInputQuantParams<uint8_t>(inputs[1]), output_params);
    }
  } else {
    FAIL() << "Unknown Mul scenario " << spec.name;
  }
}

}  // namespace test
}  // namespace onnxruntime
