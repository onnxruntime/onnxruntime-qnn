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
#include "test/providers/qnn/test_support/builder/opbuilder/quickgelu/swish_specs.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {
inline const SwishSpec& GetSwishSpec(const std::string& name) {
  const auto it = std::find_if(kSwishG04Specs.begin(), kSwishG04Specs.end(), [&name](const auto& spec) { return name == spec.name; });
  if (it == kSwishG04Specs.end()) throw std::runtime_error("Unknown Swish scenario: " + name);
  return *it;
}
inline std::vector<float> MakeSwishInputData(const SwishSpec& spec) {
  return spec.values.empty() ? GetFloatDataInRange(spec.minimum, spec.maximum, spec.count) : spec.values;
}
inline TestInputDef<float> MakeSwishInput(const SwishSpec& spec) {
  if (spec.random) return {spec.shape, false, spec.minimum, spec.maximum};
  return {spec.shape, false, MakeSwishInputData(spec)};
}
inline GetTestModelFn BuildSwishFp32Model(const SwishSpec& spec) {
  return BuildOpTestCase<float>("Swish_node", "Swish", {MakeSwishInput(spec)}, {}, {}, spec.domain);
}

inline ProviderOptions MakeSwishProviderOptions(const SwishSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (std::string(spec.mode) == "QDQ") options["offload_graph_io_quantization"] = "0";
  return options;
}

inline void AssertSwishGraph(const nlohmann::json& json, const SwishSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* sigmoid = nullptr;
  const nlohmann::json* multiply = nullptr;
  for (const auto& node : nodes) {
    EXPECT_NE(node.at("type"), "ElementWiseNeuron");
    if (node.at("type") == "Sigmoid") {
      ASSERT_EQ(sigmoid, nullptr);
      sigmoid = &node;
    }
    if (node.at("type") == "ElementWiseMultiply") {
      ASSERT_EQ(multiply, nullptr);
      multiply = &node;
    }
  }
  ASSERT_NE(sigmoid, nullptr);
  ASSERT_NE(multiply, nullptr);
  ASSERT_EQ(sigmoid->at("input_names").size(), 1u);
  ASSERT_EQ(sigmoid->at("output_names").size(), 1u);
  ASSERT_EQ(multiply->at("input_names").size(), 2u);
  ASSERT_EQ(multiply->at("output_names").size(), 1u);
  const auto input = sigmoid->at("input_names")[0].get<std::string>();
  const auto activation = sigmoid->at("output_names")[0].get<std::string>();
  EXPECT_EQ(multiply->at("input_names"), (nlohmann::json{input, activation}));
  const auto output = multiply->at("output_names")[0].get<std::string>();
  const auto dtype = std::string(spec.mode) == "Fp16" ? QNN_DATATYPE_FLOAT_16 : spec.u16 ? QNN_DATATYPE_UFIXED_POINT_16
                                                                                         : QNN_DATATYPE_UFIXED_POINT_8;
  for (const auto& name : {input, activation, output}) AssertQnnGraphTensor(tensors.at(name), spec.shape, dtype);
  EXPECT_EQ(nodes.size(), std::string(spec.mode) == "QDQ" && input != "data" ? 4u : 2u);
  if (std::string(spec.mode) == "QDQ") {
    const auto& q = tensors.at(input).at("quant_params").at("scale_offset");
    if (spec.u16) {
      const auto params = GetTestInputQuantParams<uint16_t>(MakeSwishInput(spec));
      EXPECT_FLOAT_EQ(q.at("scale").get<float>(), params.scale);
      EXPECT_EQ(q.at("offset"), -static_cast<int32_t>(params.zero_point));
    } else {
      const auto params = GetTestInputQuantParams<uint8_t>(MakeSwishInput(spec));
      EXPECT_FLOAT_EQ(q.at("scale").get<float>(), params.scale);
      EXPECT_EQ(q.at("offset"), -static_cast<int32_t>(params.zero_point));
    }
    // QuickGelu deliberately leaves intermediate encoding undefined and copies
    // input encoding to its physical output. The ONNX model retains its
    // independently CPU-derived declared output parameters.
    EXPECT_EQ(tensors.at(activation).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(tensors.at(activation).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
    EXPECT_EQ(tensors.at(output).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    AssertQnnGraphQuantParamsEqual(tensors.at(output), tensors.at(input));
    if (input != "data") {
      const nlohmann::json* quantize = nullptr;
      for (const auto& node : nodes)
        for (const auto& name : node.at("output_names"))
          if (name == input) {
            ASSERT_EQ(quantize, nullptr);
            quantize = &node;
          }
      ASSERT_NE(quantize, nullptr);
      EXPECT_EQ(quantize->at("type"), "Quantize");
    }
    if (output != "output") {
      const nlohmann::json* dequantize = nullptr;
      for (const auto& node : nodes)
        for (const auto& name : node.at("input_names"))
          if (name == output) {
            ASSERT_EQ(dequantize, nullptr);
            dequantize = &node;
          }
      ASSERT_NE(dequantize, nullptr);
      EXPECT_EQ(dequantize->at("type"), "Dequantize");
    }
  }
}

}  // namespace onnxruntime::test
