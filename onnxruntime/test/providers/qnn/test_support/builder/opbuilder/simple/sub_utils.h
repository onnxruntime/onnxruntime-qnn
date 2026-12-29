// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sub_specs.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeSubInputs(const SubSpec& spec) {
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

inline ProviderOptions MakeSubProviderOptions(const SubSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  QNN_TEST_UNUSED_PARAMETER(spec);
  options["offload_graph_io_quantization"] = "0";
  return options;
}

inline GetTestModelFn BuildSubFp32Model(const SubSpec& spec) {
  return BuildOpTestCase<float>("Sub_node", "Sub", MakeSubInputs(spec), {}, {});
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildSubQDQModel(const SubSpec& spec) {
  return BuildQDQOpTestCase<QType>("Sub_node", "Sub", MakeSubInputs(spec), {}, {},
                                   kOnnxDomain, std::string(spec.mode) == "u16");
}

template <typename QType>
inline void AssertSubOutputQuantization(const nlohmann::json& graph, const SubSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildSubFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "quantization_contract_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  AssertQnnGraphScaleZeroPoint(graph.at("graph").at("tensors").at("qdq_out_q_out"), params.scale, params.zero_point);
}

inline void AssertSubGraph(const nlohmann::json& graph, const SubSpec& spec) {
  if (std::string(spec.name) == "BinaryOp_Sub4D") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseSubtract", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 3, 8, 8}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 3, 8, 8}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 3, 8, 8}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 3, 8, 8}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 3, 8, 8}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 3, 8, 8}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "BinaryOp_Sub4D_U16") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseSubtract", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 2, 2, 2}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 2, 2, 2}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "BinaryOp_Sub4D_LargeInputs") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 4u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseSubtract", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_1"}, {"qdq_in1_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 3, 768, 1152}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {1, 3, 768, 1152}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 3, 768, 1152}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 3, 768, 1152}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 3, 768, 1152}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_1"), {1, 3, 768, 1152}, QNN_DATATYPE_FLOAT_32);
  } else if (std::string(spec.name) == "BinaryOp_Sub4D_Broadcast") {
    EXPECT_EQ(graph.at("graph").at("nodes").size(), 3u);
    AssertQnnGraphNodeByOutput(graph, "ElementWiseSubtract", {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Quantize", {"quant_input_defs_0"}, {"qdq_in0_q_out"});
    AssertQnnGraphNodeByOutput(graph, "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in0_q_out"), {1, 3, 768, 1152}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_in1_q_out"), {3, 1, 1}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_dq_out"), {1, 3, 768, 1152}, QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("qdq_out_q_out"), {1, 3, 768, 1152}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(graph.at("graph").at("tensors").at("quant_input_defs_0"), {1, 3, 768, 1152}, QNN_DATATYPE_FLOAT_32);
  } else {
    FAIL() << "Unknown Sub scenario " << spec.name;
  }
  const bool use_u16 = std::string_view(spec.mode) == "u16";
  const auto inputs = MakeSubInputs(spec);
  const auto& tensors = graph.at("graph").at("tensors");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = tensors.at("qdq_in" + std::to_string(i) + "_q_out");
    if (use_u16) {
      const auto input_params = GetTestInputQuantParams<uint16_t>(inputs[i]);
      AssertQnnGraphScaleZeroPoint(tensor, input_params.scale, input_params.zero_point);
    } else {
      const auto input_params = GetTestInputQuantParams<uint8_t>(inputs[i]);
      AssertQnnGraphScaleZeroPoint(tensor, input_params.scale, input_params.zero_point);
    }
  }
  if (use_u16) {
    AssertSubOutputQuantization<uint16_t>(graph, spec);
  } else {
    AssertSubOutputQuantization<uint8_t>(graph, spec);
  }
}

}  // namespace test
}  // namespace onnxruntime
