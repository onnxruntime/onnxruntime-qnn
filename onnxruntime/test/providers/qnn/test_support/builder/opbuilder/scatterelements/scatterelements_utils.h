// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/scatterelements/scatterelements_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/mock_node_unit.h"
#endif

namespace onnxruntime::test {

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeScatterElementsAttributes(const ScatterElementsSpec& spec) {
  if (!spec.reduction) return {};
  return {MakeAttribute("reduction", std::string(spec.reduction))};
}

inline GetTestModelFn BuildScatterElementsModel(const ScatterElementsSpec& spec) {
  const auto attributes = MakeScatterElementsAttributes(spec);
  if (spec.type == ScatterElementsType::Int32) {
    return BuildOpTestCase<int32_t, int32_t>(
        "ScatterElements_node", "ScatterElements", {TestInputDef<int32_t>({4}, false, {0, 1, 2, 3})},
        {TestInputDef<int32_t>({1}, false, {1})}, {TestInputDef<int32_t>({1}, false, {10})}, attributes);
  }
  return BuildOpTestCase<float, int64_t>(
      "ScatterElements_node", "ScatterElements", {TestInputDef<float>({4}, false, {0, 1, 2, 3})},
      {TestInputDef<int64_t>({1}, false, {1})}, {TestInputDef<float>({1}, false, {10})}, attributes);
}

inline GetTestQDQModelFn<uint8_t> BuildScatterElementsQDQModel(const ScatterElementsSpec& spec) {
  return BuildQDQOpTestCase<uint8_t, int64_t>(
      "ScatterElements_node", "ScatterElements", {TestInputDef<float>({4}, false, {0, 1, 2, 3})},
      {TestInputDef<int64_t>({1}, false, {1})}, {TestInputDef<float>({1}, false, {10})},
      MakeScatterElementsAttributes(spec), kOnnxDomain, false, true);
}

inline ProviderOptions MakeScatterElementsOptions(const ScatterElementsSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (spec.type != ScatterElementsType::Int32) {
    options["offload_graph_io_quantization"] = "0";
  }
#if defined(__linux__) && !defined(__aarch64__)
  if (spec.type == ScatterElementsType::Float) {
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
  }
#endif
  return options;
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {
inline MockNodeUnit MakeScatterElementsNode(const ScatterElementsSpec& spec) {
  std::vector<FakeOpAttr> attributes;
  if (spec.reduction) attributes.push_back(FakeOpAttr::MakeString("reduction", spec.reduction));
  const bool is_int32 = spec.type == ScatterElementsType::Int32;
  const auto type = is_int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const auto index = is_int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  return MakeMockNodeUnit("ScatterElements",
                          {MakeMockIODef("input_defs_1_0", type, std::vector<int64_t>{4}),
                           MakeMockIODef("input_defs_2_0", index, std::vector<int64_t>{1}),
                           MakeMockIODef("input_defs_3_0", type, std::vector<int64_t>{1})},
                          {MakeMockIODef("Y", type, std::vector<int64_t>{4})},
                          "ScatterElements_node", "", spec.opset, 0, std::move(attributes));
}
}  // namespace
#endif

inline void AssertScatterElementsGraph(const nlohmann::json& json, const ScatterElementsSpec& spec,
                                       const QuantParams<uint8_t>* output = nullptr) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* scatter = nullptr;
  size_t casts = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_SCATTER_ELEMENTS) {
      ASSERT_EQ(scatter, nullptr);
      scatter = &node;
    } else if (node.at("type") == QNN_OP_CAST) {
      ++casts;
    }
  }
  ASSERT_NE(scatter, nullptr);
  const auto& inputs = scatter->at("input_names");
  const auto& outputs = scatter->at("output_names");
  ASSERT_EQ(inputs.size(), 3u);
  ASSERT_EQ(outputs.size(), 1u);
  const auto& scalars = scatter->at("scalar_params");
  const auto u32 = std::to_string(QNN_DATATYPE_UINT_32);
  EXPECT_EQ(scalars.at(QNN_OP_SCATTER_ELEMENTS_PARAM_AXIS).at(u32), 0u);
  EXPECT_EQ(scalars.at(QNN_OP_SCATTER_ELEMENTS_PARAM_REDUCTION).at(u32), spec.qnn_reduction);

  const bool quantized = spec.type == ScatterElementsType::U8;
  const bool int32 = spec.type == ScatterElementsType::Int32;
  const std::string index_source = quantized ? "non_quant_input_defs_0" : "input_defs_2_0";
  const auto index = inputs.at(1).get<std::string>();
  AssertQnnGraphTensor(tensors.at(index), {1}, QNN_DATATYPE_INT_32);
  AssertQnnGraphTensor(tensors.at(index_source), {1}, int32 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_INT_64);
  EXPECT_EQ(tensors.at(index_source).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(casts, int32 ? 0u : 1u);
  if (int32) {
    EXPECT_EQ(index, index_source);
  } else {
    size_t linked = 0;
    for (const auto& node : nodes) {
      linked += node.at("type") == QNN_OP_CAST &&
                node.at("input_names") == nlohmann::json::array({index_source}) &&
                node.at("output_names") == nlohmann::json::array({index});
    }
    EXPECT_EQ(linked, 1u);
  }

  const auto data = inputs.at(0).get<std::string>();
  const auto updates = inputs.at(2).get<std::string>();
  const auto result = outputs.at(0).get<std::string>();
  const auto type = quantized ? QNN_DATATYPE_UFIXED_POINT_8 : int32 ? QNN_DATATYPE_INT_32
                                                                    : QNN_DATATYPE_FLOAT_32;
  AssertQnnGraphTensor(tensors.at(data), {4}, type);
  AssertQnnGraphTensor(tensors.at(updates), {1}, type);
  AssertQnnGraphTensor(tensors.at(result), {4}, type);
  if (!quantized) {
    EXPECT_EQ(data, "input_defs_1_0");
    EXPECT_EQ(updates, "input_defs_3_0");
    EXPECT_EQ(result, "Y");
    return;
  }

  ASSERT_NE(output, nullptr);
  auto assert_edge = [&](const char* op, const std::string& from, const std::string& to) {
    size_t linked = 0;
    for (const auto& node : nodes) {
      linked += node.at("type") == op && node.at("input_names") == nlohmann::json::array({from}) &&
                node.at("output_names") == nlohmann::json::array({to});
    }
    EXPECT_EQ(linked, 1u) << from << " -> " << to;
  };
  assert_edge(QNN_OP_QUANTIZE, "quant_input_defs_0", data);
  assert_edge(QNN_OP_QUANTIZE, "quant_input_defs_2_0", updates);
  assert_edge(QNN_OP_DEQUANTIZE, result, "qdq_out_dq_out");
  AssertQnnGraphTensor(tensors.at("quant_input_defs_0"), {4}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("quant_input_defs_2_0"), {1}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("qdq_out_dq_out"), {4}, QNN_DATATYPE_FLOAT_32);
  auto assert_encoding = [&](const std::string& name, const QuantParams<uint8_t>& params) {
    const auto& quant = tensors.at(name).at("quant_params");
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
  };
  const auto input = GetTestInputsQuantParams<uint8_t>(
      {TestInputDef<float>({4}, false, {0, 1, 2, 3}), TestInputDef<float>({1}, false, {10})});
  assert_encoding(data, input);
  assert_encoding(updates, input);
  assert_encoding(result, *output);
}

}  // namespace onnxruntime::test
