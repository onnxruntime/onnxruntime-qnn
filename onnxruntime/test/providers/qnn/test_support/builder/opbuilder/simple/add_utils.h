// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <vector>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/add_specs.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeAddInputs(const AddSpec& spec) {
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

inline ProviderOptions MakeAddProviderOptions(const AddSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "fp64") {
    options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  } else {
    options["offload_graph_io_quantization"] = "0";
  }
  return options;
}

inline GetTestModelFn BuildAddReferenceModel(const AddSpec& spec) {
  if (std::string(spec.mode) == "fp64") {
    return [spec](ModelTestBuilder& builder) {
      MakeTestInput<float>(builder, "input", MakeAddInputs(spec)[0]);
      builder.AddNode("cast1", "Cast", {"input"}, {"cast1_output"}, kOnnxDomain,
                      {builder.MakeScalarAttribute("to", static_cast<int64_t>(ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE))});
      MakeTestInput<double>(builder, "add_const", TestInputDef<double>({3}, true, {1.0, 0.5, -0.3}));
      builder.AddNode("add", "Add", {"cast1_output", "add_const"}, {"add_output"}, kOnnxDomain);
      builder.AddNode("cast2", "Cast", {"add_output"}, {"output"}, kOnnxDomain,
                      {builder.MakeScalarAttribute("to", static_cast<int64_t>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))});
      builder.MakeOutput("output");
    };
  }
  return BuildOpTestCase<float>("Add_node", "Add", MakeAddInputs(spec), {}, {});
}

template <typename Input0QType, typename Input1QType, typename OutputQType>
inline GetTestQDQModelFn<OutputQType> BuildAddQDQMixedModel(const AddSpec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<OutputQType>>& output_params) {
    const auto inputs = MakeAddInputs(spec);
    MakeTestInput<float>(builder, "input0", inputs[0]);
    if (std::string(spec.mode) == "convert_u16") {
      MakeTestInput<float>(builder, "input1", inputs[1]);
      const auto p0 = GetTestInputQuantParams<uint8_t>(inputs[0]);
      const auto p0_u16 = GetTestInputQuantParams<uint16_t>(inputs[0]);
      const auto p1 = GetTestInputQuantParams<uint16_t>(inputs[1]);
      const auto u8 = AddQDQNodePair<uint8_t>(builder, "input0_u8", "input0", p0.scale, p0.zero_point, true);
      const auto u16 = AddQDQNodePair<uint16_t>(builder, "input0_u16", u8, p0_u16.scale, p0_u16.zero_point, true);
      const auto rhs = AddQDQNodePair<uint16_t>(builder, "input1_u16", "input1", p1.scale, p1.zero_point, true);
      builder.AddNode("Add", "Add", {u16, rhs}, {"add_out"});
      AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "add_out",
                                                         output_params[0].scale, output_params[0].zero_point, true);
      return;
    }
    const auto p0 = GetTestInputQuantParams<Input0QType>(inputs[0]);
    const auto lhs = AddQDQNodePair<Input0QType>(builder, "qdq_in0", "input0", p0.scale, p0.zero_point);
    MakeTestInput<float>(builder, "input1", inputs[1]);
    const auto p1 = GetTestInputQuantParams<Input1QType>(inputs[1]);
    const auto rhs = AddQDQNodePair<Input1QType>(builder, "qdq_in1", "input1", p1.scale, p1.zero_point);
    builder.AddNode("Add", "Add", {lhs, rhs}, {"Y"}, kOnnxDomain);
    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "Y",
                                                       output_params[0].scale, output_params[0].zero_point);
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildAddQDQModel(const AddSpec& spec) {
  if constexpr (std::is_same_v<QType, uint16_t>) {
    if (std::string(spec.mode) == "convert_u16") return BuildAddQDQMixedModel<uint8_t, uint16_t, QType>(spec);
  } else {
    if (std::string(spec.mode) == "mixed_signed") return BuildAddQDQMixedModel<uint8_t, int8_t, QType>(spec);
  }
  return BuildQDQOpTestCase<QType>("Add_node", "Add", MakeAddInputs(spec), {}, {},
                                   kOnnxDomain, std::string(spec.mode) == "u16");
}

template <typename QType>
inline void AssertAddOutputQuantization(const nlohmann::json& graph, const AddSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildAddReferenceModel(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  AssertQnnGraphScaleZeroPoint(graph.at("graph").at("tensors").at("qdq_out_q_out"), params.scale, params.zero_point);
}

inline void AssertAddGraph(const nlohmann::json& graph, const AddSpec& spec) {
  if (std::string(spec.name) == "BinaryOp_Add4D") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseAdd", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "BinaryOp_Add4D_U16") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseAdd", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "BinaryOp_Add4D_FP64") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 3u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseAdd", {"cast1_output", "add_const"}, {"add_output"});
    AssertQnnGraphNodeByOutput(graph, "Cast", {"input"}, {"cast1_output"});
    AssertQnnGraphNodeByOutput(graph, "Cast", {"add_output"}, {"output"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("add_const"), {3}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("add_output"), {1, 2, 2, 3}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("cast1_output"), {1, 2, 2, 3}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input"), {1, 2, 2, 3}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("output"), {1, 2, 2, 3}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "Add_U8_U16_Convert") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 5u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseAdd", {"input0_u16_q_out", "input1_u16_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Convert", {"input0_u8_q_out"}, {"input0_u16_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input0"}, {"input0_u8_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input1"}, {"input1_u16_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input0_u16_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input0_u8_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input1_u16_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
  } else if (std::string(spec.name) == "Add_U8_S8_SameWidthSignednessMixed") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 2u);
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"input1"}, {"qdq_in1_q_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("input1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_SFIXED_POINT_8);
  } else {
    FAIL() << "Unknown Add scenario " << spec.name;
  }
  const std::string mode = spec.mode;
  const auto inputs = MakeAddInputs(spec);
  if (mode == "fp64") return;
  const auto& tensors = graph.at("graph").at("tensors");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string name = mode == "convert_u16" ? (i == 0 ? "input0_u8_q_out" : "input1_u16_q_out")
                                                   : "qdq_in" + std::to_string(i) + "_q_out";
    if (mode == "u16" || (mode == "convert_u16" && i == 1)) {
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
  if (mode == "convert_u16") {
    // This graph comes from explicit Q/DQ pairs; the second pair declares the U16 encoding.
    const auto params = GetTestInputQuantParams<uint16_t>(inputs[0]);
    AssertQnnGraphScaleZeroPoint(tensors.at("input0_u16_q_out"), params.scale, params.zero_point);
  }
  if (mode == "mixed_signed") return;  // The Add and its output QDQ remain on CPU.
  if (mode == "u16" || mode == "convert_u16") {
    AssertAddOutputQuantization<uint16_t>(graph, spec);
  } else {
    AssertAddOutputQuantization<uint8_t>(graph, spec);
  }
}

}  // namespace test
}  // namespace onnxruntime
