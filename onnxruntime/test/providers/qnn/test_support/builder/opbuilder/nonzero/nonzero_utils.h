// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "QnnTypes.h"
#include "nlohmann/json.hpp"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {

inline int64_t ComputeNonZeroOutputCapacity(const NonZeroSpec& spec) {
  return std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
}

inline ProviderOptions MakeNonZeroProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

inline void BuildNonZeroModel(ModelTestBuilder& builder, const NonZeroSpec& spec) {
  if (spec.kind == NonZeroInputKind::Bool) {
    MakeTestInput<bool>(builder, "X", TestInputDef<bool>(spec.input_shape, false, spec.bool_data));
  } else {
    MakeTestInput<float>(builder, "X", TestInputDef<float>(spec.input_shape, false, spec.float_data));
  }
  std::string input = "X";
  if (spec.kind == NonZeroInputKind::QdqU8) {
    input = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X", 0.02f, uint8_t{0});
  } else if (spec.kind == NonZeroInputKind::QdqU16) {
    input = AddQDQNodePair<uint16_t>(builder, "qdq_in", "X", 0.02f, uint16_t{0});
  }
  builder.AddNode("nonzero_node", "NonZero", {input}, {"Y"}, kOnnxDomain);
  builder.MakeOutput<int64_t>("Y", std::vector<int64_t>{static_cast<int64_t>(spec.input_shape.size()),
                                                        ComputeNonZeroOutputCapacity(spec)});
}

inline GetTestModelFn BuildNonZeroModel(const NonZeroSpec& spec) {
  return [spec](ModelTestBuilder& builder) { BuildNonZeroModel(builder, spec); };
}

inline const nlohmann::json* GetNonZeroGraphNode(const nlohmann::json& nodes,
                                                 const std::string& type,
                                                 const std::string& input = "",
                                                 const std::string& output = "") {
  const nlohmann::json* found = nullptr;
  for (const auto& node : nodes) {
    const auto& inputs = node.at("input_names");
    const auto& outputs = node.at("output_names");
    if ((!type.empty() && node.at("type") != type) ||
        (!input.empty() && std::find(inputs.begin(), inputs.end(), input) == inputs.end()) ||
        (!output.empty() && std::find(outputs.begin(), outputs.end(), output) == outputs.end())) {
      continue;
    }
    if (found != nullptr) {
      ADD_FAILURE() << "Expected a unique " << type << " node for " << input << " -> " << output;
      return nullptr;
    }
    found = &node;
  }
  return found;
}

// Check actual connected nodes, not just tensor registration. The same checks
// defend a session golden and its Accuracy fallback.
inline void AssertNonZeroTranslation(const nlohmann::json& json,
                                     const std::string& input_name,
                                     const std::string& output_name,
                                     const std::vector<int64_t>& input_shape,
                                     uint32_t source_dtype, uint32_t nonzero_dtype,
                                     bool graph_output = true) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto* nonzero = GetNonZeroGraphNode(nodes, "NonZero");
  ASSERT_NE(nonzero, nullptr);
  ASSERT_EQ(nonzero->at("input_names").size(), 1u);
  ASSERT_EQ(nonzero->at("output_names").size(), 1u);
  const auto nz_input = nonzero->at("input_names").at(0).get<std::string>();
  const auto nz_output = nonzero->at("output_names").at(0).get<std::string>();
  const auto capacity = std::accumulate(input_shape.begin(), input_shape.end(), int64_t{1}, std::multiplies<>{});
  const auto rank = static_cast<int64_t>(input_shape.size());
  AssertQnnGraphTensor(tensors.at(input_name), input_shape, source_dtype);
  AssertQnnGraphTensor(tensors.at(nz_input), input_shape, nonzero_dtype);
  AssertQnnGraphTensor(tensors.at(nz_output), {capacity, rank}, QNN_DATATYPE_INT_32);
  EXPECT_EQ(tensors.at(input_name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at(nz_output).at("type"), QNN_TENSOR_TYPE_NATIVE);

  // Trace the input bridge back to the declared graph input. BF16 framework
  // conversion may add another Cast; it cannot disconnect the FP16/QDQ path.
  std::string cursor = nz_input;
  for (size_t i = 0; cursor != input_name && i < nodes.size(); ++i) {
    const auto* producer = GetNonZeroGraphNode(nodes, "", "", cursor);
    ASSERT_NE(producer, nullptr);
    ASSERT_EQ(producer->at("input_names").size(), 1u);
    const auto type = producer->at("type").get<std::string>();
    if (nonzero_dtype == QNN_DATATYPE_FLOAT_16) {
      EXPECT_EQ(type, "Cast");
    } else {
      EXPECT_TRUE(type == "Quantize" || type == "Convert" || type == "Cast") << type;
    }
    cursor = producer->at("input_names").at(0).get<std::string>();
    EXPECT_EQ(tensors.at(cursor).at("dims"), nlohmann::json(input_shape));
  }
  ASSERT_EQ(cursor, input_name);

  const auto* transpose = GetNonZeroGraphNode(nodes, "Transpose", nz_output);
  ASSERT_NE(transpose, nullptr);
  ASSERT_EQ(transpose->at("output_names").size(), 1u);
  const auto transposed = transpose->at("output_names").at(0).get<std::string>();
  AssertQnnGraphNode(*transpose, "Transpose", {nz_output}, {transposed});
  AssertQnnGraphTensor(tensors.at(transposed), {rank, capacity}, QNN_DATATYPE_INT_32);
  const auto& perm = transpose->at("tensor_params").at("perm");
  ASSERT_EQ(perm.size(), 1u);
  AssertQnnGraphTensor(perm.begin().value(), {2}, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(perm.begin().value().at("data"), nlohmann::json({1, 0}));
  if (graph_output) {
    const auto* cast = GetNonZeroGraphNode(nodes, "Cast", transposed, output_name);
    ASSERT_NE(cast, nullptr);
    AssertQnnGraphNode(*cast, "Cast", {transposed}, {output_name});
    AssertQnnGraphTensor(tensors.at(output_name), {rank, capacity}, QNN_DATATYPE_INT_64);
    EXPECT_EQ(tensors.at(output_name).at("type"), QNN_TENSOR_TYPE_APP_READ);
  } else {
    EXPECT_EQ(transposed, output_name);
    EXPECT_EQ(tensors.at(output_name).at("type"), QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(GetNonZeroGraphNode(nodes, "Cast", transposed), nullptr);
  }
  // Integer indices have no output quantizer or quantization payload.
  EXPECT_EQ(tensors.at(output_name).at("quant_params").at("encoding"),
            QNN_QUANTIZATION_ENCODING_UNDEFINED);
}

inline void AssertNonZeroScenarioGraph(const nlohmann::json& json, const NonZeroSpec& spec,
                                       const std::string& input_name = "X",
                                       const std::string& output_name = "Y") {
  const auto source_dtype = spec.kind == NonZeroInputKind::Bool ? QNN_DATATYPE_BOOL_8 : QNN_DATATYPE_FLOAT_32;
  const auto nz_dtype = spec.kind == NonZeroInputKind::Bool     ? QNN_DATATYPE_BOOL_8
                        : spec.kind == NonZeroInputKind::QdqU8  ? QNN_DATATYPE_UFIXED_POINT_8
                        : spec.kind == NonZeroInputKind::QdqU16 ? QNN_DATATYPE_UFIXED_POINT_16
                                                                : QNN_DATATYPE_FLOAT_16;
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroTranslation(json, input_name, output_name, spec.input_shape,
                                                   source_dtype, nz_dtype));
  if (spec.kind == NonZeroInputKind::QdqU8 || spec.kind == NonZeroInputKind::QdqU16) {
    const auto& graph = json.at("graph");
    const auto* node = GetNonZeroGraphNode(graph.at("nodes"), "NonZero");
    ASSERT_NE(node, nullptr);
    const auto& quant = graph.at("tensors").at(node->at("input_names").at(0).get<std::string>()).at("quant_params");
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), 0.02f);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), 0);
  }
}

}  // namespace test
}  // namespace onnxruntime
