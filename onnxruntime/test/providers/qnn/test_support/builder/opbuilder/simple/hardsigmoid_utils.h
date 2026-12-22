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
#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardsigmoid_specs.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {
inline const HardSigmoidSpec& GetHardSigmoidSpec(const std::string& name) {
  const auto it = std::find_if(kHardSigmoidG04Specs.begin(), kHardSigmoidG04Specs.end(), [&name](const auto& spec) { return name == spec.name; });
  if (it == kHardSigmoidG04Specs.end()) throw std::runtime_error("Unknown HardSigmoid scenario: " + name);
  return *it;
}
inline std::vector<float> MakeHardSigmoidInputData(const HardSigmoidSpec& spec) {
  return spec.values.empty() ? GetFloatDataInRange(spec.minimum, spec.maximum, spec.count) : spec.values;
}
inline TestInputDef<float> MakeHardSigmoidInput(const HardSigmoidSpec& spec) {
  if (spec.random) return {spec.shape, false, spec.minimum, spec.maximum};
  return {spec.shape, false, MakeHardSigmoidInputData(spec)};
}
inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeHardSigmoidAttributes(const HardSigmoidSpec& spec) {
  if (spec.custom_attributes) return {MakeAttribute("alpha", 0.1f), MakeAttribute("beta", 0.4f)};
  return {};
}
inline GetTestModelFn BuildHardSigmoidFp32Model(const HardSigmoidSpec& spec) {
  if (std::string(spec.name) == "HardSigmoidMul_QU16_ScaleOverride") {
    return [spec](ModelTestBuilder& builder) {
      MakeTestInput<float>(builder, "input", MakeHardSigmoidInput(spec));
      builder.AddNode("HardSigmoid", "HardSigmoid", {"input"}, {"hsig_out"});
      builder.AddNode("Mul", "Mul", {"input", "hsig_out"}, {"output"});
      builder.MakeOutput("output");
    };
  }
  return BuildOpTestCase<float>("HardSigmoid_node", "HardSigmoid", {MakeHardSigmoidInput(spec)}, {}, MakeHardSigmoidAttributes(spec), spec.domain);
}

inline GetTestQDQModelFn<uint16_t> BuildHardSigmoidQDQU16Model(const HardSigmoidSpec& spec) {
  if (std::string(spec.name) == "HardSigmoidMul_QU16_ScaleOverride") {
    return [spec](ModelTestBuilder& builder, std::vector<QuantParams<uint16_t>>& output_qparams) {
      const auto input_def = MakeHardSigmoidInput(spec);
      MakeTestInput<float>(builder, "input", input_def);
      const auto params = GetTestInputQuantParams<uint16_t>(input_def);
      const auto input = AddQDQNodePair<uint16_t>(builder, "input_qdq", "input", params.scale, params.zero_point, true);
      builder.AddNode("HardSigmoid", "HardSigmoid", {input}, {"hsig_out"});
      const auto activation = AddQDQNodePair<uint16_t>(builder, "hsig_qdq", "hsig_out", 1.0f / 65536.0f, static_cast<uint16_t>(0), true);
      builder.AddNode("Mul", "Mul", {input, activation}, {"mul_out"});
      AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "output_qdq", "mul_out", output_qparams[0].scale, output_qparams[0].zero_point, true);
    };
  }
  return BuildQDQOpTestCase<uint16_t>("HardSigmoid_node", "HardSigmoid", {MakeHardSigmoidInput(spec)}, {}, MakeHardSigmoidAttributes(spec), spec.domain, spec.contrib_qdq);
}

inline ProviderOptions MakeHardSigmoidProviderOptions(const HardSigmoidSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "QDQ") options["offload_graph_io_quantization"] = "0";
  if (std::string(spec.name).find("FP32_as_FP16") != std::string::npos) {
    options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  }
  return options;
}
template <typename QType>
inline QuantParams<QType> MakeHardSigmoidOutputQuantParams(const HardSigmoidSpec& spec) {
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  OrtGlobalApiOverride real_api{OrtGetApiBase()->GetApi(ORT_API_VERSION)};
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildHardSigmoidFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "HardSigmoid_reference", model->builder.feeds_, outputs);
  if (outputs.size() != 1) throw std::runtime_error("HardSigmoid expected one CPU reference output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  return GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}

inline void AssertHardSigmoidGraph(const nlohmann::json& json, const HardSigmoidSpec& spec) {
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
    const auto input = MakeHardSigmoidInput(spec);
    if (spec.u16) {
      const auto params = GetTestInputQuantParams<uint16_t>(input);
      EXPECT_FLOAT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
      EXPECT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
    } else {
      const auto params = GetTestInputQuantParams<uint8_t>(input);
      EXPECT_FLOAT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
      EXPECT_EQ(tensors.at(input_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
    }

    const bool fixed_encoding = spec.u16;
    if (!fixed_encoding) {
      if (spec.u16) {
        const auto params = MakeHardSigmoidOutputQuantParams<uint16_t>(spec);
        EXPECT_FLOAT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
        EXPECT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
      } else {
        const auto params = MakeHardSigmoidOutputQuantParams<uint8_t>(spec);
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
  if (std::string(spec.name) == "HardSigmoidMul_QU16_ScaleOverride") {
    const nlohmann::json* multiply = nullptr;
    for (const auto& node : nodes)
      if (node.at("type") == "ElementWiseMultiply") {
        ASSERT_EQ(multiply, nullptr);
        multiply = &node;
      }
    ASSERT_NE(multiply, nullptr);
    EXPECT_EQ(multiply->at("input_names"), (nlohmann::json{input_name, output_name}));
    ASSERT_EQ(multiply->at("output_names").size(), 1u);
    const auto name = multiply->at("output_names")[0].get<std::string>();
    AssertQnnGraphTensor(tensors.at(name), spec.shape, QNN_DATATYPE_UFIXED_POINT_16);
    const auto expected_params = MakeHardSigmoidOutputQuantParams<uint16_t>(spec);
    EXPECT_FLOAT_EQ(tensors.at(name).at("quant_params").at("scale_offset").at("scale").get<float>(), expected_params.scale);
    EXPECT_EQ(tensors.at(name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(expected_params.zero_point));
  }
  const auto& params = target->at("scalar_params");
  EXPECT_EQ(params.at("operation"), (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), QNN_OP_ELEMENT_WISE_NEURON_OPERATION_HARD_SIGMOID}}));
  EXPECT_FLOAT_EQ(params.at("alpha").at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), spec.custom_attributes ? 0.1f : 0.2f);
  EXPECT_FLOAT_EQ(params.at("beta").at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), spec.custom_attributes ? 0.4f : 0.5f);
  if (spec.u16 && std::string(spec.mode) == "QDQ") {
    EXPECT_FLOAT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("scale").get<float>(), 1.0f / 65536.0f);
    EXPECT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("offset"), 0);
  }
}

}  // namespace onnxruntime::test
