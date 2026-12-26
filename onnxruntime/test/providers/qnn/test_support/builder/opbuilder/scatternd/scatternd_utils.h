// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/scatternd/scatternd_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/mock_node_unit.h"
#endif

namespace onnxruntime::test {

inline GetTestModelFn BuildScatterNDModel(const ScatterNDSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attributes;
  if (spec.reduction) {
    attributes.push_back(MakeAttribute("reduction", std::string(spec.reduction)));
  }
  return BuildOpTestCase<int64_t>("ScatterND_node", "ScatterND",
                                  {TestInputDef<int64_t>({4}, false, {0, 1, 2, 3}),
                                   TestInputDef<int64_t>({1, 1}, false, {1}),
                                   TestInputDef<int64_t>({1}, false, {10})},
                                  {}, attributes);
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {
inline MockNodeUnit MakeScatterNDNode(const ScatterNDSpec& spec) {
  std::vector<FakeOpAttr> attributes;
  if (spec.reduction) {
    attributes.push_back(FakeOpAttr::MakeString("reduction", spec.reduction));
  }
  constexpr auto type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  return MakeMockNodeUnit("ScatterND",
                          {MakeMockIODef("input_defs_1_0", type, std::vector<int64_t>{4}),
                           MakeMockIODef("input_defs_1_1", type, std::vector<int64_t>{1, 1}),
                           MakeMockIODef("input_defs_1_2", type, std::vector<int64_t>{1})},
                          {MakeMockIODef("Y", type, std::vector<int64_t>{4})},
                          "ScatterND_node", "", kScatterNDOpset, 0, std::move(attributes));
}
}  // namespace
#endif

inline void AssertScatterNDGraph(const nlohmann::json& json, const ScatterNDSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* scatter = nullptr;
  size_t casts = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_SCATTER_ND) {
      ASSERT_EQ(scatter, nullptr);
      scatter = &node;
    } else if (node.at("type") == QNN_OP_CAST) {
      ++casts;
    }
  }
  ASSERT_NE(scatter, nullptr);
  EXPECT_EQ(casts, 4u);
  const auto& inputs = scatter->at("input_names");
  const auto& outputs = scatter->at("output_names");
  ASSERT_EQ(inputs.size(), 3u);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(scatter->at("scalar_params").at(QNN_OP_SCATTER_ND_PARAM_REDUCTION).at(std::to_string(QNN_DATATYPE_UINT_32)),
            spec.qnn_reduction);

  const std::array<std::vector<int64_t>, 3> shapes{{{4}, {1, 1}, {1}}};
  for (size_t slot = 0; slot < shapes.size(); ++slot) {
    const std::string source = "input_defs_1_" + std::to_string(slot);
    const auto native = inputs.at(slot).get<std::string>();
    AssertQnnGraphTensor(tensors.at(source), shapes[slot], QNN_DATATYPE_INT_64);
    EXPECT_EQ(tensors.at(source).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    AssertQnnGraphTensor(tensors.at(native), shapes[slot], QNN_DATATYPE_INT_32);
    size_t linked = 0;
    for (const auto& node : nodes) {
      linked += node.at("type") == QNN_OP_CAST &&
                node.at("input_names") == nlohmann::json::array({source}) &&
                node.at("output_names") == nlohmann::json::array({native});
    }
    EXPECT_EQ(linked, 1u) << "Input slot " << slot;
  }
  const auto native = outputs.at(0).get<std::string>();
  AssertQnnGraphTensor(tensors.at(native), {4}, QNN_DATATYPE_INT_32);
  AssertQnnGraphTensor(tensors.at("Y"), {4}, QNN_DATATYPE_INT_64);
  EXPECT_EQ(tensors.at("Y").at("type"), QNN_TENSOR_TYPE_APP_READ);
  size_t widened = 0;
  for (const auto& node : nodes) {
    widened += node.at("type") == QNN_OP_CAST &&
               node.at("input_names") == nlohmann::json::array({native}) &&
               node.at("output_names") == nlohmann::json::array({"Y"});
  }
  EXPECT_EQ(widened, 1u);
}

}  // namespace onnxruntime::test
