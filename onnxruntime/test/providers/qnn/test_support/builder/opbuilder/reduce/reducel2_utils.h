// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnInterface.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_specs.h"

namespace onnxruntime {
namespace test {

inline void RecordReduceL2InputData(const ModelTestBuilder& builder) {
  const auto& input = builder.feeds_.at("input");
  const auto count = input.GetTensorTypeAndShapeInfo().GetElementCount();
  const float* data = input.GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_input_data", nlohmann::json(std::vector<float>(data, data + count)).dump());
}

inline std::vector<int64_t> MakeReduceL2OutputShape(const ReduceL2Spec& spec) {
  std::vector<int64_t> output;
  for (size_t index = 0; index < spec.input_shape.size(); ++index) {
    bool reduced = false;
    for (auto axis : spec.axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
      if (axis == static_cast<int64_t>(index)) reduced = true;
    }
    if (!reduced)
      output.push_back(spec.input_shape[index]);
    else if (spec.keepdims)
      output.push_back(1);
  }
  return output;
}

inline TestInputDef<float> MakeReduceL2Input(const ReduceL2Spec& spec) {
  if (spec.random_input) return TestInputDef<float>(spec.input_shape, false, spec.minimum, spec.maximum);
  const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
  return TestInputDef<float>(spec.input_shape, false, GetFloatDataInRange(spec.minimum, spec.maximum, static_cast<size_t>(count)));
}

inline GetTestModelFn BuildReduceL2SharedAxesModel() {
  return [](ModelTestBuilder& builder) {
    const auto& scenario = kReduceL2SharedAxesSpec;
    const auto& spec = scenario.reduction;
    builder.MakeInput<float>("A", spec.input_shape, scenario.input_a);
    builder.MakeInput<float>("B", spec.input_shape, scenario.input_b);
    builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims)),
        MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes))};
    builder.AddNode("reduce_A", "ReduceL2", {"A", "axes"}, {"norm_A"}, "", attrs);
    builder.AddNode("reduce_B", "ReduceL2", {"B", "axes"}, {"norm_B"}, "", attrs);
    builder.AddNode("add", "Add", {"norm_A", "norm_B"}, {"output"});
    builder.MakeOutput("output");
    // The ONNX initializer is shared; each builder may materialize its own QNN axes parameter.
    ASSERT_EQ(builder.graph_->initializer_size(), 1);
    EXPECT_EQ(builder.graph_->initializer(0).name(), "axes");
    ASSERT_EQ(builder.graph_->node_size(), 3);
    EXPECT_EQ(builder.graph_->node(0).input(1), "axes");
    EXPECT_EQ(builder.graph_->node(1).input(1), "axes");
    EXPECT_EQ(builder.graph_->node(0).input(0), "A");
    EXPECT_EQ(builder.graph_->node(1).input(0), "B");
  };
}

inline std::vector<const nlohmann::json*> GetReduceL2Nodes(const nlohmann::json& graph, const char* type) {
  std::vector<const nlohmann::json*> result;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type") == type) result.push_back(&node);
  }
  return result;
}

inline std::string GetReduceL2NodeInput(const nlohmann::json& node, size_t index = 0) {
  return node.at("input_names").at(index).get<std::string>();
}

inline std::string GetReduceL2NodeOutput(const nlohmann::json& node) {
  return node.at("output_names").at(0).get<std::string>();
}

// Framework FP32/BF16 conversion is allowed only along verified edges. It cannot hide a
// missing core node, wrong source, changed shape or quantized intermediate activation.
inline std::string GetReduceL2Source(const nlohmann::json& graph, std::string name) {
  const auto converts = GetReduceL2Nodes(graph, "Convert");
  for (size_t depth = 0; depth <= converts.size(); ++depth) {
    bool found = false;
    for (const auto* node : converts) {
      if (GetReduceL2NodeOutput(*node) == name) {
        name = GetReduceL2NodeInput(*node);
        found = true;
        break;
      }
    }
    if (!found) return name;
  }
  ADD_FAILURE() << "Cycle in Convert nodes";
  return name;
}

inline void AssertReduceL2FloatTensor(const nlohmann::json& tensor, const std::vector<int64_t>& shape) {
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  const auto dtype = tensor.at("data_type").get<int>();
  EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
  EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(tensor.at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
}

inline void AssertReduceL2Conversions(const nlohmann::json& graph) {
  const auto& tensors = graph.at("graph").at("tensors");
  for (const auto* node : GetReduceL2Nodes(graph, "Convert")) {
    ASSERT_EQ(node->at("input_names").size(), 1u);
    ASSERT_EQ(node->at("output_names").size(), 1u);
    const auto& input = tensors.at(GetReduceL2NodeInput(*node));
    const auto& output = tensors.at(GetReduceL2NodeOutput(*node));
    EXPECT_EQ(input.at("dims"), output.at("dims"));
    AssertReduceL2FloatTensor(input, input.at("dims").get<std::vector<int64_t>>());
    AssertReduceL2FloatTensor(output, input.at("dims").get<std::vector<int64_t>>());
    EXPECT_NE(input.at("data_type"), output.at("data_type"));
  }
}

inline void AssertReduceL2Decomposition(const nlohmann::json& graph, const ReduceL2Spec& spec,
                                        const nlohmann::json& multiply, const nlohmann::json& sum,
                                        const nlohmann::json& root) {
  ASSERT_EQ(multiply.at("input_names").size(), 2u);
  ASSERT_EQ(multiply.at("output_names").size(), 1u);
  EXPECT_EQ(GetReduceL2NodeInput(multiply), GetReduceL2NodeInput(multiply, 1));
  ASSERT_EQ(sum.at("input_names").size(), 1u);
  ASSERT_EQ(sum.at("output_names").size(), 1u);
  ASSERT_EQ(root.at("input_names").size(), 1u);
  ASSERT_EQ(root.at("output_names").size(), 1u);
  EXPECT_EQ(GetReduceL2Source(graph, GetReduceL2NodeInput(sum)), GetReduceL2NodeOutput(multiply));
  EXPECT_EQ(GetReduceL2Source(graph, GetReduceL2NodeInput(root)), GetReduceL2NodeOutput(sum));
  const auto& axes = sum.at("tensor_params").at("axes");
  ASSERT_EQ(axes.size(), 1u);
  const auto param = axes.begin().value();
  EXPECT_EQ(param.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(param.at("dims"), nlohmann::json(std::vector<size_t>{spec.axes.size()}));
  EXPECT_EQ(param.at("data"), nlohmann::json(spec.axes));
  EXPECT_EQ(sum.at("scalar_params").at("keep_dims").at(std::to_string(QNN_DATATYPE_BOOL_8)),
            spec.keepdims ? 1 : 0);
  const auto& tensors = graph.at("graph").at("tensors");
  AssertReduceL2FloatTensor(tensors.at(GetReduceL2NodeInput(multiply)), spec.input_shape);
  AssertReduceL2FloatTensor(tensors.at(GetReduceL2NodeOutput(multiply)), spec.input_shape);
  AssertReduceL2FloatTensor(tensors.at(GetReduceL2NodeOutput(sum)), MakeReduceL2OutputShape(spec));
  AssertReduceL2FloatTensor(tensors.at(GetReduceL2NodeOutput(root)), MakeReduceL2OutputShape(spec));
}

inline void AssertReduceL2QuantizedTensor(const nlohmann::json& tensor, const ReduceL2Spec& spec,
                                          const std::vector<int64_t>& shape, float scale, int64_t zero_point) {
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  const auto dtype = spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 ? QNN_DATATYPE_UFIXED_POINT_16
                     : spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 ? QNN_DATATYPE_SFIXED_POINT_8
                                                                            : QNN_DATATYPE_UFIXED_POINT_8;
  EXPECT_EQ(tensor.at("data_type"), dtype);
  const auto& params = tensor.at("quant_params");
  EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(params.at("scale_offset").at("offset"), -zero_point);
}

inline void AssertReduceL2Graph(const nlohmann::json& graph, const ReduceL2Spec& spec,
                                float input_scale = 0, int64_t input_zp = 0,
                                float output_scale = 0, int64_t output_zp = 0, bool session = false,
                                const std::string& graph_output_name = "output") {
  const auto multiply = GetReduceL2Nodes(graph, "ElementWiseMultiply");
  const auto sum = GetReduceL2Nodes(graph, "ReduceSum");
  const auto root = GetReduceL2Nodes(graph, "ElementWiseSquareRoot");
  ASSERT_EQ(multiply.size(), 1u);
  ASSERT_EQ(sum.size(), 1u);
  ASSERT_EQ(root.size(), 1u);
  AssertReduceL2Decomposition(graph, spec, *multiply[0], *sum[0], *root[0]);
  AssertReduceL2Conversions(graph);
  const bool quantized = spec.qdq_dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  const auto quantize = GetReduceL2Nodes(graph, "Quantize");
  const auto dequantize = GetReduceL2Nodes(graph, "Dequantize");
  const size_t qdq_count = quantized ? (session ? 2u : 1u) : 0u;
  ASSERT_EQ(quantize.size(), qdq_count);
  ASSERT_EQ(dequantize.size(), qdq_count);
  EXPECT_EQ(graph.at("graph").at("nodes").size(), 3u + 2u * qdq_count + GetReduceL2Nodes(graph, "Convert").size());
  const auto& tensors = graph.at("graph").at("tensors");
  if (!quantized) {
    EXPECT_EQ(GetReduceL2Source(graph, GetReduceL2NodeInput(*multiply[0])), "input");
    EXPECT_EQ(GetReduceL2Source(graph, "output"), GetReduceL2NodeOutput(*root[0]));
    EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
    return;
  }
  const nlohmann::json* input_dq = nullptr;
  const nlohmann::json* output_q = nullptr;
  for (const auto* node : dequantize) {
    if (GetReduceL2NodeOutput(*node) == GetReduceL2Source(graph, GetReduceL2NodeInput(*multiply[0]))) input_dq = node;
  }
  for (const auto* node : quantize) {
    if (GetReduceL2Source(graph, GetReduceL2NodeInput(*node)) == GetReduceL2NodeOutput(*root[0])) output_q = node;
  }
  ASSERT_NE(input_dq, nullptr);
  ASSERT_NE(output_q, nullptr);
  AssertReduceL2QuantizedTensor(tensors.at(GetReduceL2NodeInput(*input_dq)), spec, spec.input_shape, input_scale, input_zp);
  AssertReduceL2QuantizedTensor(tensors.at(GetReduceL2NodeOutput(*output_q)), spec, MakeReduceL2OutputShape(spec), output_scale, output_zp);
  if (session) {
    const auto* input_q = quantize[0] == output_q ? quantize[1] : quantize[0];
    const auto* output_dq = dequantize[0] == input_dq ? dequantize[1] : dequantize[0];
    EXPECT_EQ(GetReduceL2NodeOutput(*input_q), GetReduceL2NodeInput(*input_dq));
    EXPECT_EQ(GetReduceL2NodeInput(*output_dq), GetReduceL2NodeOutput(*output_q));
    EXPECT_EQ(GetReduceL2NodeInput(*input_q), "input");
    EXPECT_EQ(GetReduceL2NodeOutput(*output_dq), graph_output_name);
    AssertReduceL2FloatTensor(tensors.at("input"), spec.input_shape);
    AssertReduceL2FloatTensor(tensors.at(graph_output_name), MakeReduceL2OutputShape(spec));
    EXPECT_EQ(tensors.at(GetReduceL2NodeInput(*input_q)).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at(GetReduceL2NodeOutput(*output_dq)).at("type"), QNN_TENSOR_TYPE_APP_READ);
  } else {
    EXPECT_EQ(GetReduceL2NodeInput(*input_dq), "input");
    EXPECT_EQ(GetReduceL2NodeOutput(*output_q), "output");
    EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  }
}

inline void AssertReduceL2SharedAxesGraph(const nlohmann::json& graph) {
  const auto multiply = GetReduceL2Nodes(graph, "ElementWiseMultiply");
  const auto sum = GetReduceL2Nodes(graph, "ReduceSum");
  const auto root = GetReduceL2Nodes(graph, "ElementWiseSquareRoot");
  const auto add = GetReduceL2Nodes(graph, "ElementWiseAdd");
  ASSERT_EQ(multiply.size(), 2u);
  ASSERT_EQ(sum.size(), 2u);
  ASSERT_EQ(root.size(), 2u);
  ASSERT_EQ(add.size(), 1u);
  EXPECT_EQ(graph.at("graph").at("nodes").size(), 7u + GetReduceL2Nodes(graph, "Convert").size());
  AssertReduceL2Conversions(graph);
  std::vector<std::string> sources;
  std::vector<std::string> roots;
  const auto& spec = kReduceL2SharedAxesSpec.reduction;
  for (const auto* mul : multiply) {
    const nlohmann::json* matching_sum = nullptr;
    const nlohmann::json* matching_root = nullptr;
    for (const auto* s : sum) {
      if (GetReduceL2Source(graph, GetReduceL2NodeInput(*s)) == GetReduceL2NodeOutput(*mul)) matching_sum = s;
    }
    ASSERT_NE(matching_sum, nullptr);
    for (const auto* r : root) {
      if (GetReduceL2Source(graph, GetReduceL2NodeInput(*r)) == GetReduceL2NodeOutput(*matching_sum)) matching_root = r;
    }
    ASSERT_NE(matching_root, nullptr);
    AssertReduceL2Decomposition(graph, spec, *mul, *matching_sum, *matching_root);
    sources.push_back(GetReduceL2Source(graph, GetReduceL2NodeInput(*mul)));
    roots.push_back(GetReduceL2NodeOutput(*matching_root));
  }
  EXPECT_NE(sources[0], sources[1]);
  EXPECT_TRUE((sources[0] == "A" && sources[1] == "B") || (sources[0] == "B" && sources[1] == "A"));
  ASSERT_EQ(add[0]->at("input_names").size(), 2u);
  ASSERT_EQ(add[0]->at("output_names").size(), 1u);
  const auto first = GetReduceL2Source(graph, GetReduceL2NodeInput(*add[0]));
  const auto second = GetReduceL2Source(graph, GetReduceL2NodeInput(*add[0], 1));
  EXPECT_TRUE((first == roots[0] && second == roots[1]) || (first == roots[1] && second == roots[0]));
  EXPECT_EQ(GetReduceL2Source(graph, "output"), GetReduceL2NodeOutput(*add[0]));
  const auto& tensors = graph.at("graph").at("tensors");
  EXPECT_EQ(tensors.at("A").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("B").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  AssertReduceL2FloatTensor(tensors.at("A"), spec.input_shape);
  AssertReduceL2FloatTensor(tensors.at("B"), spec.input_shape);
  AssertReduceL2FloatTensor(tensors.at("output"), MakeReduceL2OutputShape(spec));
}

}  // namespace test
}  // namespace onnxruntime
