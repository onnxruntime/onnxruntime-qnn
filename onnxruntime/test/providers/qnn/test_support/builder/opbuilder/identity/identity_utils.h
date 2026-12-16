// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/identity/identity_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {

inline TestInputDef<float> IdentityFloatInput(const IdentitySpec& spec) {
  return {spec.shape, false, spec.float_min, spec.float_max};
}

inline GetTestModelFn BuildIdentityFloatModel(const IdentitySpec& spec) {
  return BuildOpTestCase<float>("Identity_node", "Identity", {IdentityFloatInput(spec)}, {}, {});
}

inline GetTestModelFn BuildIdentityInt32Model(const IdentitySpec& spec) {
  return BuildOpTestCase<int32_t>("Identity_node", "Identity",
                                  {TestInputDef<int32_t>(spec.shape, false, spec.int_min, spec.int_max)}, {}, {});
}

inline QuantParams<uint8_t> IdentityInputQparams(const IdentitySpec& spec) {
  return GetTestInputQuantParams<uint8_t>(IdentityFloatInput(spec));
}

// Preserve the legacy output perturbation instead of the helper's CPU range.
inline GetTestQDQModelFn<uint8_t> BuildQDQIdentityModel(const IdentitySpec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    QNN_TEST_UNUSED_PARAMETER(output_qparams);
    MakeTestInput(builder, "input", IdentityFloatInput(spec));
    const auto params = IdentityInputQparams(spec);
    const auto input = AddQDQNodePair<uint8_t>(builder, "qdq_in", "input", params.scale, params.zero_point);
    builder.AddNode("Identity_node", "Identity", {input}, {"identity_out"});
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "identity_out",
                                                   params.scale * spec.output_scale_factor, params.zero_point);
  };
}

// Both the session graph and numerical fallback check optimizer-elided Identity.
inline void AssertIdentityQdqSessionGraph(const nlohmann::json& json, const IdentitySpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 2u);
  const auto quant = std::find_if(nodes.cbegin(), nodes.cend(), [](const auto& node) { return node.at("type") == "Quantize"; });
  const auto dequant = std::find_if(nodes.cbegin(), nodes.cend(), [](const auto& node) { return node.at("type") == "Dequantize"; });
  ASSERT_NE(quant, nodes.cend());
  ASSERT_NE(dequant, nodes.cend());
  AssertQnnGraphNode(quant.value(), "Quantize", {"input"}, {"qdq_in_q_out"});
  AssertQnnGraphNode(dequant.value(), "Dequantize", {"qdq_in_q_out"}, {"qdq_out_dq_out"});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at("input"), spec.shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("qdq_out_dq_out"), spec.shape, QNN_DATATYPE_FLOAT_32);
  const auto& intermediate = tensors.at("qdq_in_q_out");
  AssertQnnGraphTensor(intermediate, spec.shape, QNN_DATATYPE_UFIXED_POINT_8);
  const auto params = IdentityInputQparams(spec);
  EXPECT_EQ(intermediate.at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(intermediate.at("quant_params").at("scale_offset").at("scale").get<float>(), params.scale);
  EXPECT_EQ(intermediate.at("quant_params").at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
}

inline void AssertIdentityTransposeGraph(const nlohmann::json& json, const IdentitySpec& spec,
                                         const std::string& input_name, const std::string& output_name) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto node = nodes.cbegin();
  AssertQnnGraphNode(node.value(), "Transpose", {input_name}, {output_name});
  const auto& parameters = node.value().at("tensor_params").at("perm");
  ASSERT_EQ(parameters.size(), 1u);
  const auto perm_it = parameters.cbegin();
  const auto& perm = perm_it.value();
  std::vector<uint32_t> identity(spec.shape.size());
  std::iota(identity.begin(), identity.end(), 0);
  EXPECT_EQ(perm.at("data"), nlohmann::json(identity));
  EXPECT_EQ(perm.at("dims"), nlohmann::json(std::vector<size_t>{spec.shape.size()}));
  EXPECT_EQ(perm.at("data_type"), QNN_DATATYPE_UINT_32);
  const auto dtype = spec.kind == IdentityDataKind::Int32 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32;
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at(input_name), spec.shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), spec.shape, dtype);
  EXPECT_EQ(tensors.at(input_name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at(output_name).at("type"), QNN_TENSOR_TYPE_APP_READ);
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {

// TU-local linkage matches the mock initializer registry.
inline MockNodeUnit MakeIdentityNode(const IdentitySpec& spec) {
  g_mock_init_reg.clear();
  if (spec.kind == IdentityDataKind::QDQUint8) {
    const auto params = IdentityInputQparams(spec);
    const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", params.scale);
    const auto* input_zp = g_mock_init_reg.AddScalarUint8("input_zp", params.zero_point);
    const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", params.scale * spec.output_scale_factor);
    const auto* output_zp = g_mock_init_reg.AddScalarUint8("output_zp", params.zero_point);
    auto input = MakeMockQDQIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.shape, input_scale, input_zp);
    auto output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.shape, output_scale, output_zp);
    return MakeMockQDQNodeUnit("Identity", {input}, {output}, "identity_node", "", spec.opset);
  }
  const auto dtype = spec.kind == IdentityDataKind::Int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  return MakeMockNodeUnit("Identity", {MakeMockIODef("data", dtype, spec.shape)},
                          {MakeMockIODef("output", dtype, spec.shape)}, "identity_node", "", spec.opset);
}

}  // namespace
#endif

}  // namespace onnxruntime::test
