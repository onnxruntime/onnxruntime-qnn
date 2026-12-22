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
#include "test/providers/qnn/test_support/builder/opbuilder/simple/softplus_specs.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {
inline const SoftplusSpec& GetSoftplusSpec(const std::string& name) {
  const auto it = std::find_if(kSoftplusG04Specs.begin(), kSoftplusG04Specs.end(), [&name](const auto& spec) { return name == spec.name; });
  if (it == kSoftplusG04Specs.end()) throw std::runtime_error("Unknown Softplus scenario: " + name);
  return *it;
}
inline std::vector<float> MakeSoftplusInputData(const SoftplusSpec& spec) {
  return spec.values.empty() ? GetFloatDataInRange(spec.minimum, spec.maximum, spec.count) : spec.values;
}
inline TestInputDef<float> MakeSoftplusInput(const SoftplusSpec& spec) {
  if (spec.random) return {spec.shape, false, spec.minimum, spec.maximum};
  return {spec.shape, false, MakeSoftplusInputData(spec)};
}
inline GetTestModelFn BuildSoftplusFp32Model(const SoftplusSpec& spec) {
  return BuildOpTestCase<float>("Softplus_node", "Softplus", {MakeSoftplusInput(spec)}, {}, {}, spec.domain);
}
inline GetTestQDQModelFn<uint8_t> BuildSoftplusQDQU8Model(const SoftplusSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Softplus_node", "Softplus", {MakeSoftplusInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}

inline ProviderOptions MakeSoftplusProviderOptions(const SoftplusSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "QDQ") options["offload_graph_io_quantization"] = "0";
  return options;
}
template <typename QType>
inline QuantParams<QType> MakeSoftplusOutputQuantParams(const SoftplusSpec& spec) {
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  OrtGlobalApiOverride real_api{OrtGetApiBase()->GetApi(ORT_API_VERSION)};
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildSoftplusFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "Softplus_reference", model->builder.feeds_, outputs);
  if (outputs.size() != 1) throw std::runtime_error("Softplus expected one CPU reference output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  return GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}

inline void AssertSoftplusGraph(const nlohmann::json& json, const SoftplusSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* target = nullptr;
  const std::string expected = "ElementWiseNeuron";
  for (const auto& node : nodes) {
    if (node.at("type") == expected) {
      ASSERT_EQ(target, nullptr);
      target = &node;
    }
  }
  ASSERT_NE(target, nullptr);
  ASSERT_EQ(target->at("input_names").size(), 1u);
  ASSERT_EQ(target->at("output_names").size(), 1u);
  const auto input_name = target->at("input_names")[0].get<std::string>();
  const auto output_name = target->at("output_names")[0].get<std::string>();
  EXPECT_NE(input_name, output_name);
  uint32_t dtype = std::string(spec.mode) == "Fp16" ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
  if (std::string(spec.mode) == "QDQ") dtype = spec.u16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  AssertQnnGraphTensor(tensors.at(input_name), spec.shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), spec.shape, dtype);
  if (std::string(spec.mode) == "QDQ") {
    EXPECT_EQ(tensors.at(input_name).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_EQ(tensors.at(output_name).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    const auto input = MakeSoftplusInput(spec);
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
        const auto params = MakeSoftplusOutputQuantParams<uint16_t>(spec);
        EXPECT_FLOAT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
        EXPECT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
      } else {
        const auto params = MakeSoftplusOutputQuantParams<uint8_t>(spec);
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
  const auto& params = target->at("scalar_params");
  EXPECT_EQ(params.at("operation"), (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), QNN_OP_ELEMENT_WISE_NEURON_OPERATION_SOFTPLUS}}));
  EXPECT_FLOAT_EQ(params.at("beta").at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), 1.0f);
  EXPECT_FLOAT_EQ(params.at("threshold").at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), 20.0f);
  if (std::string(spec.name) == "NeuronOpType_Softplus") {
    size_t quantize = 0, dequantize = 0;
    for (const auto& node : nodes) {
      quantize += node.at("type") == "Quantize";
      dequantize += node.at("type") == "Dequantize";
    }
    EXPECT_EQ(quantize, 1u);
    EXPECT_EQ(dequantize, 1u);
    EXPECT_EQ(nodes.size(), 3u);
  }
}

}  // namespace onnxruntime::test
