// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <map>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lrn/lrn_specs.h"

namespace onnxruntime {
namespace test {

// Session Snapshot and Accuracy use the legacy's first ordered random draw.
// Keep its requested range: raw-data extrema would change input qparams.
inline TestInputDef<float> MakeLRNInput(const LrnSpec& spec) {
  TestInputDef<float> input(spec.shape, false,
                            MakeRandomFloatInput(spec.shape, {spec.min, spec.max, 2345}));
  input.OverrideValueRange(spec.min, spec.max);
  return input;
}

// Genuinely shared by the Session Snapshot reference and Accuracy reference.
inline GetTestModelFn BuildLRNFp32Model(const TestInputDef<float>& input, const LrnSpec& spec) {
  return [input, spec](ModelTestBuilder& builder) {
    builder.graph_->set_name("lrn_graph");
    MakeTestInput(builder, "X", input);
    builder.MakeOutput("Y");
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        builder.MakeScalarAttribute("size", spec.size),
        builder.MakeScalarAttribute("alpha", spec.alpha),
        builder.MakeScalarAttribute("beta", spec.beta),
        builder.MakeScalarAttribute("bias", spec.bias)};
    builder.AddNode("lrn", "LRN", {"X"}, {"Y"}, "", attrs);
  };
}

// Shared graph construction preserves the ONNX uint8 QDQ domain and the
// output parameters supplied by each tier's actual CPU reference run.
inline GetTestQDQModelFn<uint8_t> BuildLRNQDQU8Model(
    const TestInputDef<float>& input, const LrnSpec& spec,
    std::vector<QuantParams<uint8_t>>* observed_output_params = nullptr) {
  return [input, spec, observed_output_params](ModelTestBuilder& builder,
                                               std::vector<QuantParams<uint8_t>>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    if (observed_output_params != nullptr) *observed_output_params = output_params;
    const auto input_params = GetTestInputQuantParams<uint8_t>(input);
    ::testing::Test::RecordProperty("input_data", nlohmann::json(input.GetRawData()).dump());
    ::testing::Test::RecordProperty("input_scale", nlohmann::json(input_params.scale).dump());
    ::testing::Test::RecordProperty("input_zero_point", std::to_string(input_params.zero_point));
    ::testing::Test::RecordProperty("output_scale", nlohmann::json(output_params[0].scale).dump());
    ::testing::Test::RecordProperty("output_zero_point", std::to_string(output_params[0].zero_point));
    builder.graph_->set_name("qdq_lrn_graph");
    MakeTestInput(builder, "X", input);
    const auto x_qdq = AddQDQNodePair<uint8_t>(builder, "qdq_x", "X", input_params.scale,
                                               input_params.zero_point);
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        builder.MakeScalarAttribute("size", spec.size),
        builder.MakeScalarAttribute("alpha", spec.alpha),
        builder.MakeScalarAttribute("beta", spec.beta),
        builder.MakeScalarAttribute("bias", spec.bias)};
    builder.AddNode("lrn", "LRN", {x_qdq}, {"Y"}, "", attrs);
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "Y",
                                                   output_params[0].scale, output_params[0].zero_point);
  };
}

// Both graph and numerical owners defend the emitted LRN session contract.
// Follow edges instead of relying on QNN-generated node/tensor identifiers.
inline void AssertLRNQDQU8Graph(const nlohmann::json& graph, const LrnSpec& spec,
                                const QuantParams<uint8_t>& input_params,
                                const QuantParams<uint8_t>& output_params) {
  using Json = nlohmann::json;
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  std::map<std::string, std::vector<const Json*>> ops;
  std::map<std::string, const Json*> producers;
  for (const auto& node : nodes) {
    ASSERT_EQ(node.at("input_names").size(), 1u);
    ASSERT_EQ(node.at("output_names").size(), 1u);
    for (const auto* field : {"input_names", "output_names"}) {
      ASSERT_TRUE(tensors.contains(node.at(field).at(0).get<std::string>()));
    }
    ops[node.at("type").get<std::string>()].push_back(&node);
    ASSERT_TRUE(producers.emplace(node.at("output_names").at(0).get<std::string>(), &node).second);
  }
  ASSERT_EQ(nodes.size(), 5u);
  ASSERT_EQ(ops[QNN_OP_LRN].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_TRANSPOSE].size(), 2u);
  ASSERT_EQ(ops[QNN_OP_QUANTIZE].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_DEQUANTIZE].size(), 1u);
  auto input = [](const Json& node) { return node.at("input_names").at(0).get<std::string>(); };
  auto output = [](const Json& node) { return node.at("output_names").at(0).get<std::string>(); };
  const auto& lrn = *ops[QNN_OP_LRN][0];
  ASSERT_NE(producers.find(input(lrn)), producers.end());
  const auto& to_nhwc = *producers.at(input(lrn));
  ASSERT_EQ(to_nhwc.at("type"), QNN_OP_TRANSPOSE);
  ASSERT_NE(producers.find(input(to_nhwc)), producers.end());
  const auto& quantize = *producers.at(input(to_nhwc));
  ASSERT_EQ(quantize.at("type"), QNN_OP_QUANTIZE);
  const auto& dequantize = *ops[QNN_OP_DEQUANTIZE][0];
  ASSERT_NE(producers.find(input(dequantize)), producers.end());
  const auto& to_nchw = *producers.at(input(dequantize));
  ASSERT_EQ(to_nchw.at("type"), QNN_OP_TRANSPOSE);
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(lrn, QNN_OP_LRN, {output(to_nhwc)}, {input(to_nchw)}));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(quantize, QNN_OP_QUANTIZE, {"X"}, {input(to_nhwc)}));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(dequantize, QNN_OP_DEQUANTIZE, {output(to_nchw)}, {output(dequantize)}));
  ASSERT_EQ(spec.shape.size(), 4u);
  const std::vector<int64_t> nhwc{spec.shape[0], spec.shape[2], spec.shape[3], spec.shape[1]};
  for (const auto* transpose : {&to_nhwc, &to_nchw}) {
    const auto& perm = transpose->at("tensor_params").at(QNN_OP_TRANSPOSE_PARAM_PERM);
    ASSERT_EQ(perm.size(), 1u);
    EXPECT_EQ(perm.begin().value().at("data"),
              transpose == &to_nhwc ? Json({0, 2, 3, 1}) : Json({0, 3, 1, 2}));
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParamsEqual(tensors.at(input(*transpose)),
                                                           tensors.at(output(*transpose))));
  }
  auto assert_quantized = [&](const std::string& name, const std::vector<int64_t>& shape,
                              const QuantParams<uint8_t>& expected) {
    const auto& tensor = tensors.at(name);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensor, shape, QNN_DATATYPE_UFIXED_POINT_8));
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_EQ(params.at("scale_offset").at("scale"), Json(expected.scale));
    EXPECT_EQ(params.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point));
  };
  ASSERT_NO_FATAL_FAILURE(assert_quantized(output(quantize), spec.shape, input_params));
  ASSERT_NO_FATAL_FAILURE(assert_quantized(input(lrn), nhwc, input_params));
  ASSERT_NO_FATAL_FAILURE(assert_quantized(output(lrn), nhwc, output_params));
  ASSERT_NO_FATAL_FAILURE(assert_quantized(input(dequantize), spec.shape, output_params));
  for (const auto& name : {std::string("X"), output(dequantize)}) {
    const auto& tensor = tensors.at(name);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensor, spec.shape, QNN_DATATYPE_FLOAT_32));
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(tensor.at("type"), name == "X" ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ);
  }
  const auto& scalars = lrn.at("scalar_params");
  EXPECT_EQ(scalars.at(QNN_OP_LRN_PARAM_RADIUS), (Json{{std::to_string(QNN_DATATYPE_INT_32), (spec.size - 1) / 2}}));
  EXPECT_EQ(scalars.at(QNN_OP_LRN_PARAM_ALPHA), (Json{{std::to_string(QNN_DATATYPE_FLOAT_32), spec.alpha / static_cast<float>(spec.size)}}));
  EXPECT_EQ(scalars.at(QNN_OP_LRN_PARAM_BETA), (Json{{std::to_string(QNN_DATATYPE_FLOAT_32), spec.beta}}));
  EXPECT_EQ(scalars.at(QNN_OP_LRN_PARAM_BIAS), (Json{{std::to_string(QNN_DATATYPE_FLOAT_32), spec.bias}}));
  EXPECT_EQ(scalars.at(QNN_OP_LRN_PARAM_REGION), (Json{{std::to_string(QNN_DATATYPE_UINT_32), QNN_OP_LRN_REGION_ACROSS_CHANNEL}}));
}

}  // namespace test
}  // namespace onnxruntime
