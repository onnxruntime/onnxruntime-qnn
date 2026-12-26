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
#include "test/providers/qnn/test_support/builder/opbuilder/simple/gelu_specs.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {
inline const GeluSpec& GetGeluSpec(const std::string& name) {
  const auto it = std::find_if(kGeluG04Specs.begin(), kGeluG04Specs.end(), [&name](const auto& spec) { return name == spec.name; });
  if (it == kGeluG04Specs.end()) throw std::runtime_error("Unknown Gelu scenario: " + name);
  return *it;
}
inline std::vector<float> MakeGeluInputData(const GeluSpec& spec) {
  return spec.values.empty() ? GetFloatDataInRange(spec.minimum, spec.maximum, spec.count) : spec.values;
}
inline TestInputDef<float> MakeGeluInput(const GeluSpec& spec) {
  if (spec.random) return {spec.shape, false, spec.minimum, spec.maximum};
  return {spec.shape, false, MakeGeluInputData(spec)};
}
inline GetTestModelFn BuildGeluFp32Model(const GeluSpec& spec) {
  return BuildOpTestCase<float>("Gelu_node", "Gelu", {MakeGeluInput(spec)}, {}, {}, spec.domain);
}

inline ProviderOptions MakeGeluProviderOptions(const GeluSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "QDQ") options["offload_graph_io_quantization"] = "0";
  return options;
}
template <typename QType>
inline QuantParams<QType> MakeGeluOutputQuantParams(const GeluSpec& spec) {
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  OrtGlobalApiOverride real_api{OrtGetApiBase()->GetApi(ORT_API_VERSION)};
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildGeluFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "Gelu_reference", model->builder.feeds_, outputs);
  if (outputs.size() != 1) throw std::runtime_error("Gelu expected one CPU reference output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  return GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}
inline void AssertGeluGraph(const nlohmann::json& json, const GeluSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* target = nullptr;
  const std::string expected = QNN_OP_GELU;
  for (const auto& node : nodes) {
    EXPECT_NE(node.at("type"), "ElementWiseNeuron") << "Dedicated Gelu lowering must not use legacy Neuron";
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
    const auto input = MakeGeluInput(spec);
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
        const auto params = MakeGeluOutputQuantParams<uint16_t>(spec);
        EXPECT_FLOAT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
        EXPECT_EQ(tensors.at(output_name).at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
      } else {
        const auto params = MakeGeluOutputQuantParams<uint8_t>(spec);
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

class QnnIrGeluHtpBackendTests : public QnnHTPBackendTests {
 protected:
  void SetUp() override {
    QnnHTPBackendTests::SetUp();
    if (IsSkipped() || HasFatalFailure()) return;
    const auto support = IsIRBackendSupported();
    if (support == BackendSupport::UNSUPPORTED) GTEST_SKIP() << "QNN IR backend unavailable";
    ASSERT_EQ(support, BackendSupport::SUPPORTED) << "Failed to resolve QNN IR support";
// Linux x86_64 sets an explicit FP16 simulator SoC in MakeGeluRank3ProviderOptions.
// On other supported host/device profiles, use the observed HTP architecture.
#if defined(_WIN32) || (defined(__linux__) && defined(__aarch64__))
    const auto status = EnsurePlatformAttributes(Ort::Logger());
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_TRUE(HasPlatformAttributes());
    ASSERT_NE(GetPlatformAttributes().htp_arch, QNN_HTP_DEVICE_ARCH_NONE);
    if (ShouldSkipIfHtpArchIsLessThanOrEqualTo(QNN_HTP_DEVICE_ARCH_V68)) GTEST_SKIP() << "FP16 requires HTP architecture newer than V68";
#endif
  }
};
inline std::vector<float> MakeGeluInputData(const GeluRank3Spec& spec) {
  return GetFloatDataInRange(-1.0f, 1.0f, spec.transpose_consumer ? 128 * 16384 : 6);
}
inline GetTestModelFn BuildGeluRank3Model(const GeluRank3Spec& spec) {
  return [spec](ModelTestBuilder& builder) {
    builder.MakeInput<float>("input", spec.input_shape, MakeGeluInputData(spec));
    if (spec.transpose_consumer) {
      builder.MakeInitializer<float>("dense_weight", {128, 32}, GetFloatDataInRange(-0.1f, 0.1f, 128 * 32));
      const auto perm = builder.MakeIntsAttribute("perm", {0, 2, 1});
      builder.AddNode("gelu", "Gelu", {"input"}, {"gelu_channels_first"});
      builder.AddNode("transpose_out", "Transpose", {"gelu_channels_first"}, {"gelu_out"}, kOnnxDomain, {perm});
      builder.AddNode("dense", "MatMul", {"gelu_out", "dense_weight"}, {"output"});
    } else {
      builder.AddNode("gelu", "Gelu", {"input"}, {"gelu_out"});
      builder.AddNode("relu", "Relu", {"gelu_out"}, {"output"});
    }
    builder.MakeOutput<float>("output", spec.output_shape);
  };
}
inline ProviderOptions MakeGeluRank3ProviderOptions() {
  ProviderOptions options{{"backend_type", "htp"}, {"enable_htp_fp16_precision", "1"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = "87";
#endif
  return options;
}
inline void AssertGeluSessionOutputs(const Ort::Session& session, const GeluRank3Spec& spec) {
  ASSERT_EQ(session.GetOutputCount(), 1u);
  const auto output_type = session.GetOutputTypeInfo(0);
  const auto info = output_type.GetTensorTypeAndShapeInfo();
  EXPECT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  EXPECT_EQ(info.GetShape(), spec.output_shape);
}
inline const nlohmann::json* GetGeluGraphProducer(const nlohmann::json& nodes, const std::string& output) {
  const nlohmann::json* result = nullptr;
  for (const auto& node : nodes)
    for (const auto& name : node.at("output_names"))
      if (name == output) {
        EXPECT_EQ(result, nullptr) << "Multiple producers for " << output;
        result = &node;
      }
  return result;
}
inline const nlohmann::json* GetGeluGraphConsumer(const nlohmann::json& nodes, const std::string& input) {
  const nlohmann::json* result = nullptr;
  for (const auto& node : nodes)
    for (const auto& name : node.at("input_names"))
      if (name == input) {
        EXPECT_EQ(result, nullptr) << "Multiple consumers for " << input;
        result = &node;
      }
  return result;
}
inline void AssertGeluRank3Graph(const nlohmann::json& json, const GeluRank3Spec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* gelu = nullptr;
  for (const auto& node : nodes)
    if (node.at("type") == "Gelu") {
      ASSERT_EQ(gelu, nullptr);
      gelu = &node;
    }
  ASSERT_NE(gelu, nullptr);
  ASSERT_EQ(gelu->at("input_names").size(), 1u);
  ASSERT_EQ(gelu->at("output_names").size(), 1u);
  const auto input = gelu->at("input_names")[0].get<std::string>();
  const auto output = gelu->at("output_names")[0].get<std::string>();
  AssertQnnGraphTensor(tensors.at(input), spec.gelu_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(output), spec.gelu_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, QNN_DATATYPE_FLOAT_32);
  if (!spec.transpose_consumer) {
    ASSERT_EQ(nodes.size(), 2u);
    EXPECT_EQ(input, "input");
    EXPECT_EQ(output, "gelu_out");
    const auto* relu = GetGeluGraphConsumer(nodes, output);
    ASSERT_NE(relu, nullptr);
    AssertQnnGraphNode(*relu, "Relu", {output}, {"output"});
    return;
  }
  ASSERT_EQ(nodes.size(), 9u);
  const auto* input_reshape = GetGeluGraphProducer(nodes, input);
  ASSERT_NE(input_reshape, nullptr);
  EXPECT_EQ(input_reshape->at("type"), "Reshape");
  ASSERT_EQ(input_reshape->at("input_names").size(), 1u);
  const auto view_input = input_reshape->at("input_names")[0].get<std::string>();
  AssertQnnGraphTensor(tensors.at(view_input), {1, 16384, 128}, QNN_DATATYPE_FLOAT_32);
  const auto* transpose = GetGeluGraphProducer(nodes, view_input);
  ASSERT_NE(transpose, nullptr);
  AssertQnnGraphNode(*transpose, "Transpose", {"input"}, {view_input});
  const auto& permutation = transpose->at("tensor_params").at("perm");
  ASSERT_EQ(permutation.size(), 1u);
  const auto perm_it = permutation.cbegin();
  EXPECT_EQ(perm_it.value().at("data"), (nlohmann::json{0, 2, 1}));
  EXPECT_EQ(perm_it.value().at("dims"), (nlohmann::json{3}));
  EXPECT_EQ(perm_it.value().at("data_type"), QNN_DATATYPE_UINT_32);
  const auto* output_reshape = GetGeluGraphConsumer(nodes, output);
  ASSERT_NE(output_reshape, nullptr);
  EXPECT_EQ(output_reshape->at("type"), "Reshape");
  ASSERT_EQ(output_reshape->at("output_names").size(), 1u);
  const auto view_output = output_reshape->at("output_names")[0].get<std::string>();
  AssertQnnGraphTensor(tensors.at(view_output), {1, 16384, 128}, QNN_DATATYPE_FLOAT_32);
  const auto* inverse_transpose = GetGeluGraphConsumer(nodes, view_output);
  ASSERT_NE(inverse_transpose, nullptr);
  AssertQnnGraphNode(*inverse_transpose, "Transpose", {view_output}, {"gelu_channels_first"});
  const auto& inverse_permutation = inverse_transpose->at("tensor_params").at("perm");
  ASSERT_EQ(inverse_permutation.size(), 1u);
  const auto inverse_it = inverse_permutation.cbegin();
  EXPECT_EQ(inverse_it.value().at("data"), (nlohmann::json{0, 2, 1}));
  AssertQnnGraphTensor(tensors.at("gelu_channels_first"), spec.input_shape, QNN_DATATYPE_FLOAT_32);
  const auto* original_transpose = GetGeluGraphConsumer(nodes, "gelu_channels_first");
  ASSERT_NE(original_transpose, nullptr);
  AssertQnnGraphNode(*original_transpose, "Transpose", {"gelu_channels_first"}, {"gelu_out"});
  const auto& original_permutation = original_transpose->at("tensor_params").at("perm");
  ASSERT_EQ(original_permutation.size(), 1u);
  const auto original_it = original_permutation.cbegin();
  EXPECT_EQ(original_it.value().at("data"), (nlohmann::json{0, 2, 1}));
  const auto* dense_input_reshape = GetGeluGraphConsumer(nodes, "gelu_out");
  ASSERT_NE(dense_input_reshape, nullptr);
  EXPECT_EQ(dense_input_reshape->at("type"), "Reshape");
  ASSERT_EQ(dense_input_reshape->at("output_names").size(), 1u);
  const auto dense_input = dense_input_reshape->at("output_names")[0].get<std::string>();
  AssertQnnGraphTensor(tensors.at(dense_input), {16384, 128}, QNN_DATATYPE_FLOAT_32);
  const auto* fully_connected = GetGeluGraphConsumer(nodes, dense_input);
  ASSERT_NE(fully_connected, nullptr);
  EXPECT_EQ(fully_connected->at("type"), "FullyConnected");
  ASSERT_EQ(fully_connected->at("input_names").size(), 2u);
  ASSERT_EQ(fully_connected->at("output_names").size(), 1u);
  EXPECT_EQ(fully_connected->at("input_names")[0], dense_input);
  const auto weight = fully_connected->at("input_names")[1].get<std::string>();
  AssertQnnGraphTensor(tensors.at(weight), {32, 128}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at(weight).at("type"), QNN_TENSOR_TYPE_STATIC);
  const auto dense_output = fully_connected->at("output_names")[0].get<std::string>();
  AssertQnnGraphTensor(tensors.at(dense_output), {16384, 32}, QNN_DATATYPE_FLOAT_32);
  const auto* dense_output_reshape = GetGeluGraphConsumer(nodes, dense_output);
  ASSERT_NE(dense_output_reshape, nullptr);
  AssertQnnGraphNode(*dense_output_reshape, "Reshape", {dense_output}, {"output"});
}

}  // namespace onnxruntime::test
