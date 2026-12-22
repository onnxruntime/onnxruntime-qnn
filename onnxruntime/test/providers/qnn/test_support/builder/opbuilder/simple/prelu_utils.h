// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <type_traits>
#include <stdexcept>
#include "QnnOpDef.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/prelu_specs.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {
inline const PReluSpec& GetPReluSpec(const std::string& name) {
  const auto it = std::find_if(kPReluG04Specs.begin(), kPReluG04Specs.end(), [&name](const auto& spec) { return name == spec.name; });
  if (it == kPReluG04Specs.end()) throw std::runtime_error("Unknown PRelu scenario: " + name);
  return *it;
}
inline std::vector<float> MakePReluInputData(const PReluSpec& spec) {
  return spec.values.empty() ? GetFloatDataInRange(spec.minimum, spec.maximum, spec.count) : spec.values;
}
inline TestInputDef<float> MakePReluInput(const PReluSpec& spec) {
  if (spec.random) return {spec.shape, false, spec.minimum, spec.maximum};
  return {spec.shape, false, MakePReluInputData(spec)};
}
inline std::vector<TestInputDef<float>> MakePReluInputs(const PReluSpec& spec) {
  return {MakePReluInput(spec), TestInputDef<float>(spec.shape, std::string(spec.name) == "BinaryOp_PRelu_StaticSlopes", GetFloatDataInRange(-1.0f, 1.0f, 8))};
}
inline GetTestModelFn BuildPReluFp32Model(const PReluSpec& spec) {
  return BuildOpTestCase<float>("PRelu_node", "PRelu", MakePReluInputs(spec), {}, {});
}

inline ProviderOptions MakePReluProviderOptions(const PReluSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "QDQ") options["offload_graph_io_quantization"] = "0";
  return options;
}
template <typename QType>
inline QuantParams<QType> MakePReluOutputQuantParams(const PReluSpec& spec) {
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  OrtGlobalApiOverride real_api{OrtGetApiBase()->GetApi(ORT_API_VERSION)};
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildPReluFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "PRelu_reference", model->builder.feeds_, outputs);
  if (outputs.size() != 1) throw std::runtime_error("PRelu expected one CPU reference output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  return GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}
inline void AssertPReluGraph(const nlohmann::json& json, const PReluSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* target = nullptr;
  const std::string expected = QNN_OP_PRELU;
  for (const auto& node : nodes) {
    EXPECT_NE(node.at("type"), "ElementWiseNeuron") << "Dedicated PRelu lowering must not use legacy Neuron";
    if (node.at("type") == expected) {
      ASSERT_EQ(target, nullptr);
      target = &node;
    }
  }
  ASSERT_NE(target, nullptr);
  ASSERT_EQ(target->at("input_names").size(), 2u);
  ASSERT_EQ(target->at("output_names").size(), 1u);
  const auto input_name = target->at("input_names")[0].get<std::string>();
  const auto output_name = target->at("output_names")[0].get<std::string>();
  EXPECT_NE(input_name, output_name);
  const auto slope_name = target->at("input_names")[1].get<std::string>();
  EXPECT_NE(slope_name, input_name);
  AssertQnnGraphTensor(tensors.at(slope_name), spec.shape, QNN_DATATYPE_UFIXED_POINT_8);
  const auto slope_params = GetTestInputQuantParams<uint8_t>(MakePReluInputs(spec)[1]);
  EXPECT_FLOAT_EQ(tensors.at(slope_name).at("quant_params").at("scale_offset").at("scale").get<float>(), slope_params.scale);
  EXPECT_EQ(tensors.at(slope_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(slope_params.zero_point));
  const bool static_slope = std::string(spec.name) == "BinaryOp_PRelu_StaticSlopes";
  EXPECT_EQ(tensors.at(slope_name).at("type"), static_slope ? QNN_TENSOR_TYPE_STATIC : slope_name == "slope" ? QNN_TENSOR_TYPE_APP_WRITE
                                                                                                             : QNN_TENSOR_TYPE_NATIVE);
  if (!static_slope && slope_name != "slope") {
    const nlohmann::json* quantize_slope = nullptr;
    for (const auto& node : nodes)
      for (const auto& name : node.at("output_names"))
        if (name == slope_name) {
          ASSERT_EQ(quantize_slope, nullptr);
          quantize_slope = &node;
        }
    ASSERT_NE(quantize_slope, nullptr);
    EXPECT_EQ(quantize_slope->at("type"), "Quantize");
  }
  uint32_t dtype = std::string(spec.mode) == "Fp16" ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
  if (std::string(spec.mode) == "QDQ") dtype = spec.u16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  AssertQnnGraphTensor(tensors.at(input_name), spec.shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), spec.shape, dtype);
  if (std::string(spec.mode) == "QDQ") {
    EXPECT_EQ(tensors.at(input_name).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_EQ(tensors.at(output_name).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    const auto input = MakePReluInput(spec);
    if (spec.u16) {
      const auto params = GetTestInputQuantParams<uint16_t>(input);
      EXPECT_FLOAT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
      EXPECT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
    } else {
      const auto params = GetTestInputQuantParams<uint8_t>(input);
      EXPECT_FLOAT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
      EXPECT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
    }

    const bool fixed_encoding = false;
    if (!fixed_encoding) {
      if (spec.u16) {
        const auto params = MakePReluOutputQuantParams<uint16_t>(spec);
        EXPECT_FLOAT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
        EXPECT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
      } else {
        const auto params = MakePReluOutputQuantParams<uint8_t>(spec);
        EXPECT_FLOAT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
        EXPECT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
      }
    }
    size_t producers = 0;
    for (const auto& node : nodes) {
      if (&node == target) continue;
      for (const auto& name : node.at("output_names"))
        if (name == input_name) ++producers;
    }
    if (input_name == "data") {
      EXPECT_EQ(producers, 0u);
      EXPECT_EQ(tensors.at(input_name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    } else {
      ASSERT_EQ(producers, 1u);
      const nlohmann::json* quantize = nullptr;
      for (const auto& node : nodes)
        for (const auto& name : node.at("output_names"))
          if (name == input_name) quantize = &node;
      ASSERT_NE(quantize, nullptr);
      EXPECT_EQ(quantize->at("type"), "Quantize");
      ASSERT_EQ(quantize->at("input_names").size(), 1u);
      const auto source = quantize->at("input_names")[0].get<std::string>();
      AssertQnnGraphTensor(tensors.at(source), spec.shape, QNN_DATATYPE_FLOAT_32);
      EXPECT_EQ(tensors.at(source).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    }
    if (output_name == "output") {
      EXPECT_EQ(tensors.at(output_name).at("type"), QNN_TENSOR_TYPE_APP_READ);
    } else if (std::string(spec.name) != "HardSigmoidMul_QU16_ScaleOverride" && std::string(spec.name) != "Sigmoid_U16In_U8Out_Mixed") {
      const nlohmann::json* dequantize = nullptr;
      for (const auto& node : nodes)
        for (const auto& name : node.at("input_names"))
          if (name == output_name) {
            ASSERT_EQ(dequantize, nullptr);
            dequantize = &node;
          }
      ASSERT_NE(dequantize, nullptr);
      EXPECT_EQ(dequantize->at("type"), "Dequantize");
      ASSERT_EQ(dequantize->at("output_names").size(), 1u);
      const auto destination = dequantize->at("output_names")[0].get<std::string>();
      AssertQnnGraphTensor(tensors.at(destination), spec.shape, QNN_DATATYPE_FLOAT_32);
      EXPECT_EQ(tensors.at(destination).at("type"), QNN_TENSOR_TYPE_APP_READ);
    }
  }
}

}  // namespace onnxruntime::test
