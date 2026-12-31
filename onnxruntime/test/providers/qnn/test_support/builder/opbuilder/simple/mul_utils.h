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
inline void AssertMulOutputQuantization(const nlohmann::json& quantized_output, const MulSpec& spec,
                                        const nlohmann::json* native_output = nullptr) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildMulFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  AssertQnnGraphScaleZeroPoint(quantized_output, params.scale, params.zero_point);
  if (native_output != nullptr) {
    // Preserve the declared U16 output's encoded interval in 255 U8 steps.
    // 65535 / 255 is 257; adding 128 before division rounds to the nearest integer.
    AssertQnnGraphScaleZeroPoint(*native_output, params.scale * 257.0f,
                                 (static_cast<int32_t>(params.zero_point) + 128) / 257);
  }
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

struct MulMixedQDQEdges {
  std::string lhs_quantized;
  std::string rhs_quantized;
  std::string output_quantized;
  std::string converted_lhs;
  std::string native_output;
};

inline void AssertMulInputConvertGraph(const nlohmann::json& graph, const std::vector<int64_t>& lhs_shape,
                                       const std::string& converted_lhs, std::string& lhs_quantized) {
  std::vector<std::string> inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, converted_lhs, QNN_OP_CONVERT, 1u, inputs));
  lhs_quantized = inputs.front();
  AssertQnnGraphTensor(graph.at("graph").at("tensors").at(converted_lhs), lhs_shape, QNN_DATATYPE_UFIXED_POINT_16);
}

inline void AssertMulOutputConvertGraph(const nlohmann::json& graph, const std::vector<int64_t>& output_shape,
                                        const std::string& output_quantized, std::string& native_output) {
  std::vector<std::string> inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, output_quantized, QNN_OP_CONVERT, 1u, inputs));
  native_output = inputs.front();
  AssertQnnGraphTensor(graph.at("graph").at("tensors").at(native_output), output_shape, QNN_DATATYPE_UFIXED_POINT_8);
}

inline void AssertMulMixedQDQGraph(const nlohmann::json& graph, const MulSpec& spec, bool convert_input,
                                   MulMixedQDQEdges& edges) {
  const auto& qnn_graph = graph.at("graph");
  const auto& tensors = qnn_graph.at("tensors");
  ASSERT_EQ(qnn_graph.at("nodes").size(), 5u);
  ASSERT_EQ(spec.inputs.size(), 2u);

  // Walk back from the model output. Intermediate names come from the compiled graph.
  const std::string output = "qdq_out_dq_out";
  std::vector<std::string> producer_inputs;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, output, QNN_OP_DEQUANTIZE, 1u, producer_inputs));
  edges.output_quantized = producer_inputs.front();
  if (!convert_input) {
    ASSERT_NO_FATAL_FAILURE(AssertMulOutputConvertGraph(graph, spec.output_shape, edges.output_quantized, edges.native_output));
  }
  const auto& mul_output = convert_input ? edges.output_quantized : edges.native_output;
  ASSERT_NO_FATAL_FAILURE(AssertMulGraphProducerInputs(graph, mul_output, QNN_OP_ELEMENT_WISE_MULTIPLY, 2u, producer_inputs));
  edges.lhs_quantized = producer_inputs[0];
  edges.rhs_quantized = producer_inputs[1];
  if (convert_input) {
    edges.converted_lhs = edges.lhs_quantized;
    ASSERT_NO_FATAL_FAILURE(AssertMulInputConvertGraph(graph, spec.inputs[0].shape, edges.converted_lhs, edges.lhs_quantized));
  }

  AssertQnnGraphNodeByOutput(graph, QNN_OP_QUANTIZE, {"input0"}, {edges.lhs_quantized});
  AssertQnnGraphNodeByOutput(graph, QNN_OP_QUANTIZE, {"input1"}, {edges.rhs_quantized});
  AssertQnnGraphTensor(tensors.at("input0"), spec.inputs[0].shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("input1"), spec.inputs[1].shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(edges.lhs_quantized), spec.inputs[0].shape, QNN_DATATYPE_UFIXED_POINT_8);
  AssertQnnGraphTensor(tensors.at(edges.rhs_quantized), spec.inputs[1].shape,
                       convert_input ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8);
  AssertQnnGraphTensor(tensors.at(edges.output_quantized), spec.output_shape, QNN_DATATYPE_UFIXED_POINT_16);
  AssertQnnGraphTensor(tensors.at(output), spec.output_shape, QNN_DATATYPE_FLOAT_32);
}

inline void AssertMulGraph(const nlohmann::json& graph, const MulSpec& spec) {
  const std::string_view mode = spec.mode;
  const bool mixed_inputs = mode == "mixed_inputs";
  const bool mixed_output = mode == "mixed_output";
  const bool use_u16 = mode == "u16";
  MulMixedQDQEdges edges;
  if (mixed_inputs || mixed_output) {
    ASSERT_NO_FATAL_FAILURE(AssertMulMixedQDQGraph(graph, spec, mixed_inputs, edges));
  } else if (mode == "u8" || use_u16) {
    AssertBinaryQDQGraph(graph, QNN_OP_ELEMENT_WISE_MULTIPLY,
                         spec.inputs[0].shape, spec.inputs[1].shape, spec.output_shape,
                         use_u16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8);
    edges.lhs_quantized = "qdq_in0_q_out";
    edges.rhs_quantized = "qdq_in1_q_out";
    edges.output_quantized = "qdq_out_q_out";
  } else {
    FAIL() << "Unknown Mul scenario " << spec.name;
  }

  const auto inputs = MakeMulInputs(spec);
  const auto& tensors = graph.at("graph").at("tensors");
  const auto assert_input_quantization = [&](const std::string& name, const auto& params) {
    AssertQnnGraphScaleZeroPoint(tensors.at(name), params.scale, params.zero_point);
  };
  if (use_u16) {
    assert_input_quantization(edges.lhs_quantized, GetTestInputQuantParams<uint16_t>(inputs[0]));
  } else {
    const auto lhs_params = GetTestInputQuantParams<uint8_t>(inputs[0]);
    assert_input_quantization(edges.lhs_quantized, lhs_params);
    if (mixed_inputs) {
      // Widening the first input preserves its encoded interval with 257 U16 steps per U8 step.
      AssertQnnGraphScaleZeroPoint(tensors.at(edges.converted_lhs), lhs_params.scale / 257.0f,
                                   static_cast<int32_t>(lhs_params.zero_point) * 257);
    }
  }
  if (use_u16 || mixed_inputs) {
    assert_input_quantization(edges.rhs_quantized, GetTestInputQuantParams<uint16_t>(inputs[1]));
  } else {
    assert_input_quantization(edges.rhs_quantized, GetTestInputQuantParams<uint8_t>(inputs[1]));
  }
  if (use_u16 || mixed_inputs || mixed_output) {
    AssertMulOutputQuantization<uint16_t>(tensors.at(edges.output_quantized), spec,
                                          mixed_output ? &tensors.at(edges.native_output) : nullptr);
  } else {
    AssertMulOutputQuantization<uint8_t>(tensors.at(edges.output_quantized), spec);
  }
}

}  // namespace test
}  // namespace onnxruntime
