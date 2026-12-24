// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/depthtospace_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline TestInputDef<float> MakeDepthToSpaceInput() {
  return {kDepthToSpaceInputNchw, false, kDepthToSpaceInputValues};
}

inline const nlohmann::json* FindDepthToSpaceGraphNode(const nlohmann::json& nodes, const char* type,
                                                       const char* edge_field = nullptr, const std::string& edge = {}) {
  const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const auto& node) {
    if (node.at("type") != type) return false;
    if (!edge_field) return true;
    const auto& names = node.at(edge_field);
    return std::find(names.begin(), names.end(), edge) != names.end();
  });
  return it == nodes.end() ? nullptr : &*it;
}

inline void AssertDepthToSpaceLayoutTranspose(const nlohmann::json& transpose, const std::vector<uint32_t>& expected) {
  const auto& perm = transpose.at("tensor_params").at(QNN_OP_TRANSPOSE_PARAM_PERM);
  ASSERT_EQ(perm.size(), 1u);
  EXPECT_EQ(perm.begin()->at("data"), expected);
}

inline void AssertDepthToSpaceGraph(const nlohmann::json& json, const DepthToSpaceSpec& spec,
                                    uint32_t dtype, bool direct, float input_scale = 0.f, int32_t input_offset = 0,
                                    float output_scale = 0.f, int32_t output_offset = 0) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto* shuffle = FindDepthToSpaceGraphNode(nodes, QNN_OP_DEPTH_TO_SPACE);
  ASSERT_NE(shuffle, nullptr);
  ASSERT_EQ(std::count_if(nodes.begin(), nodes.end(), [](const auto& node) {
              return node.at("type") == QNN_OP_DEPTH_TO_SPACE;
            }),
            1);
  const auto inputs = shuffle->at("input_names").get<std::vector<std::string>>();
  const auto outputs = shuffle->at("output_names").get<std::vector<std::string>>();
  ASSERT_EQ(inputs.size(), 1u);
  ASSERT_EQ(outputs.size(), 1u);
  if (direct) {
    EXPECT_EQ(inputs.front(), "input");
    EXPECT_EQ(outputs.front(), "output");
  }
  AssertQnnGraphTensor(tensors.at(inputs.front()), kDepthToSpaceInputNhwc, dtype);
  AssertQnnGraphTensor(tensors.at(outputs.front()), kDepthToSpaceOutputNhwc, dtype);

  const auto& block_sizes = shuffle->at("tensor_params").at(QNN_OP_DEPTH_TO_SPACE_PARAM_BLOCK_SIZE);
  ASSERT_EQ(block_sizes.size(), 1u);
  const auto& block = *block_sizes.begin();
  AssertQnnGraphTensor(block, {2}, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(block.at("data"), (std::vector<int64_t>{kDepthToSpaceBlock, kDepthToSpaceBlock}));
  const auto& mode = shuffle->at("scalar_params").at(QNN_OP_DEPTH_TO_SPACE_PARAM_MODE);
  EXPECT_EQ(mode.at(std::to_string(QNN_DATATYPE_UINT_32)), spec.crd ? QNN_OP_DEPTH_TO_SPACE_MODE_CRD : QNN_OP_DEPTH_TO_SPACE_MODE_DCR);
  if (dtype != QNN_DATATYPE_FLOAT_32) {
    AssertQnnGraphScaleOffset(tensors.at(inputs.front()), input_scale, input_offset);
    AssertQnnGraphScaleOffset(tensors.at(outputs.front()), output_scale, output_offset);
  }
}

inline void AppendDepthToSpaceIdentityConv(ModelTestBuilder& builder, const std::string& input,
                                           const std::string& output) {
  std::vector<float> weights(16, 0.f);
  for (size_t i = 0; i < 4; ++i) {
    weights[i * 4 + i] = 1.f;
  }
  builder.MakeInitializer<float>("W", {4, 4, 1, 1}, weights);
  builder.MakeInitializer<float>("B", {4}, std::vector<float>(4, 0.f));

  builder.AddNode("Conv", "Conv", {input, "W", "B"}, {output}, kOnnxDomain,
                  {builder.MakeStringAttribute("auto_pad", "NOTSET"),
                   builder.MakeIntsAttribute("pads", {0, 0, 0, 0}),
                   builder.MakeIntsAttribute("strides", {1, 1}),
                   builder.MakeIntsAttribute("dilations", {1, 1})});
}

inline GetTestQDQModelFn<uint8_t> BuildDepthToSpaceQDQU8ConvModel(const DepthToSpaceSpec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    ASSERT_EQ(output_qparams.size(), 1u);
    const auto input = MakeDepthToSpaceInput();
    MakeTestInput<float>(builder, "X", input);
    const auto qp = GetTestInputQuantParams<uint8_t>(input);
    const auto x_dq = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X", qp.scale, qp.zero_point);
    AppendDepthToSpaceIdentityConv(builder, x_dq, "C");
    builder.AddQuantizeLinearNode<uint8_t>("shuffle_in_q", "C", qp.scale, qp.zero_point, "Cq");
    builder.AddNode("Shuffle", "DepthToSpace", {"Cq"}, {"Sq"}, kOnnxDomain,
                    {test::MakeAttribute("blocksize", kDepthToSpaceBlock), test::MakeAttribute("mode", spec.mode)});
    builder.AddDequantizeLinearNode<uint8_t>("shuffle_out_dq", "Sq", output_qparams.front().scale,
                                             output_qparams.front().zero_point, "Y");
    builder.MakeOutput("Y");
  };
}

inline void AssertDepthToSpaceQuantizedProducerGraph(const nlohmann::json& json, const DepthToSpaceSpec& spec) {
  const auto qp = GetDataQuantParams<uint8_t>(gsl::span<const float>(kDepthToSpaceInputValues));
  const auto offset = -static_cast<int32_t>(qp.zero_point);
  ASSERT_NO_FATAL_FAILURE(AssertDepthToSpaceGraph(json, spec, QNN_DATATYPE_UFIXED_POINT_8, false,
                                                  qp.scale, offset, qp.scale, offset));

  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto* shuffle = FindDepthToSpaceGraphNode(nodes, QNN_OP_DEPTH_TO_SPACE);
  ASSERT_NE(shuffle, nullptr);
  const auto conv_edge = shuffle->at("input_names").at(0).get<std::string>();
  const auto shuffle_edge = shuffle->at("output_names").at(0).get<std::string>();
  const auto* conv = FindDepthToSpaceGraphNode(nodes, QNN_OP_CONV_2D, "output_names", conv_edge);
  ASSERT_NE(conv, nullptr) << "Conv2d must produce the quantized shuffle input directly";
  EXPECT_EQ(conv->at("output_names"), std::vector<std::string>{conv_edge});

  const auto* transpose = FindDepthToSpaceGraphNode(nodes, QNN_OP_TRANSPOSE, "input_names", shuffle_edge);
  ASSERT_NE(transpose, nullptr);
  ASSERT_EQ(transpose->at("output_names").size(), 1u);
  AssertDepthToSpaceLayoutTranspose(*transpose, {0, 3, 1, 2});
  const auto dq_edge = transpose->at("output_names").at(0).get<std::string>();
  const auto* dq = FindDepthToSpaceGraphNode(nodes, QNN_OP_DEQUANTIZE, "input_names", dq_edge);
  ASSERT_NE(dq, nullptr);
  AssertQnnGraphNode(*dq, QNN_OP_DEQUANTIZE, {dq_edge}, {"Y"});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at(dq_edge), kDepthToSpaceOutputNchw, QNN_DATATYPE_UFIXED_POINT_8);
  AssertQnnGraphScaleOffset(tensors.at(dq_edge), qp.scale, offset);
  AssertQnnGraphTensor(tensors.at("Y"), kDepthToSpaceOutputNchw, QNN_DATATYPE_FLOAT_32);
}

}  // namespace onnxruntime::test
