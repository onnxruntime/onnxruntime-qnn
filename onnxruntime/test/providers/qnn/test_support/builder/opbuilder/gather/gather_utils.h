// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/test_support/builder/opbuilder/gather/gather_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_utils.h"

namespace onnxruntime {
namespace test {

// Gather's shared-index scenario preserves the complete legacy graph. NonZero has one immediate Reshape
// consumer; the later Cast's int32 indices fan out to two Gather nodes.
inline void BuildNonZeroGatherModel(ModelTestBuilder& builder) {
  const auto& spec = GetNonZeroGatherSpec();
  MakeTestInput<float>(builder, "mask", TestInputDef<float>(spec.input_shape, false, spec.float_data));
  builder.AddNode("nonzero_node", "NonZero", {"mask"}, {"nonzero_out"}, kOnnxDomain);
  builder.MakeOutput<int64_t>("nonzero_out", std::vector<int64_t>{1, 5});
  builder.Make1DInitializer<int64_t>("reshape_shape", {5});
  builder.AddNode("reshape_node", "Reshape", {"nonzero_out", "reshape_shape"}, {"indices_i64"}, kOnnxDomain);
  builder.AddNode("cast_node", "Cast", {"indices_i64"}, {"indices_i32"}, kOnnxDomain,
                  {MakeAttribute("to", int64_t{ONNX_NAMESPACE::TensorProto_DataType_INT32})});
  builder.MakeInitializer<int32_t>("data1", {5}, {10, 20, 30, 40, 50});
  builder.AddNode("gather_node1", "Gather", {"data1", "indices_i32"}, {"output1"}, kOnnxDomain,
                  {MakeAttribute("axis", int64_t{0})});
  builder.MakeOutput<int32_t>("output1", std::vector<int64_t>{5});
  builder.MakeInitializer<int32_t>("data2", {5}, {100, 200, 300, 400, 500});
  builder.AddNode("gather_node2", "Gather", {"data2", "indices_i32"}, {"output2"}, kOnnxDomain,
                  {MakeAttribute("axis", int64_t{0})});
  builder.MakeOutput<int32_t>("output2", std::vector<int64_t>{5});
}

inline void AssertNonZeroGatherGraph(const nlohmann::json& json) {
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroScenarioGraph(json, GetNonZeroGatherSpec(), "mask", "nonzero_out"));
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto* gather1 = FindNonZeroGraphNode(nodes, "Gather", "", "output1");
  const auto* gather2 = FindNonZeroGraphNode(nodes, "Gather", "", "output2");
  ASSERT_NE(gather1, nullptr);
  ASSERT_NE(gather2, nullptr);
  ASSERT_EQ(gather1->at("input_names").size(), 2u);
  ASSERT_EQ(gather2->at("input_names").size(), 2u);
  const auto indices = gather1->at("input_names").at(1).get<std::string>();
  EXPECT_EQ(gather2->at("input_names").at(1), indices);
  AssertQnnGraphNode(*gather1, "Gather", {"data1", indices}, {"output1"});
  AssertQnnGraphNode(*gather2, "Gather", {"data2", indices}, {"output2"});
  AssertQnnGraphTensor(tensors.at(indices), {5}, QNN_DATATYPE_INT_32);
  const auto* cast = FindNonZeroGraphNode(nodes, "Cast", "", indices);
  ASSERT_NE(cast, nullptr);
  ASSERT_EQ(cast->at("input_names").size(), 1u);
  const auto reshaped = cast->at("input_names").at(0).get<std::string>();
  // Internal INT64 ONNX values are represented as INT32 on HTP. Because
  // nonzero_out is also a graph output, ProcessInt64Tensors inserts the
  // consumer's INT64 -> INT32 bridge before Reshape.
  AssertQnnGraphTensor(tensors.at(reshaped), {5}, QNN_DATATYPE_INT_32);
  const auto* reshape = FindNonZeroGraphNode(nodes, "Reshape", "", reshaped);
  ASSERT_NE(reshape, nullptr);
  ASSERT_EQ(reshape->at("input_names").size(), 1u);
  const auto reshape_input = reshape->at("input_names").at(0).get<std::string>();
  AssertQnnGraphNode(*reshape, "Reshape", {reshape_input}, {reshaped});
  AssertQnnGraphTensor(tensors.at(reshape_input), {1, 5}, QNN_DATATYPE_INT_32);
  const auto* input_cast = FindNonZeroGraphNode(nodes, "Cast", "nonzero_out", reshape_input);
  ASSERT_NE(input_cast, nullptr);
  AssertQnnGraphNode(*input_cast, "Cast", {"nonzero_out"}, {reshape_input});
  for (const auto* gather : {gather1, gather2}) {
    const auto& axis = gather->at("scalar_params").at("axis");
    ASSERT_EQ(axis.size(), 1u);
    EXPECT_EQ(axis.begin().value(), 0);
  }
  for (const auto* name : {"data1", "data2"}) {
    AssertQnnGraphTensor(tensors.at(name), {5}, QNN_DATATYPE_INT_32);
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_STATIC);
  }
  for (const auto* name : {"output1", "output2"}) {
    AssertQnnGraphTensor(tensors.at(name), {5}, QNN_DATATYPE_INT_32);
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_APP_READ);
  }
}

}  // namespace test
}  // namespace onnxruntime
