// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnInterface.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_specs.h"

namespace onnxruntime {
namespace test {

inline void RecordReduceL2Input(const ModelTestBuilder& builder) {
  const auto& input = builder.feeds_.at("input");
  const auto count = input.GetTensorTypeAndShapeInfo().GetElementCount();
  const float* data = input.GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_input_data", nlohmann::json(std::vector<float>(data, data + count)).dump());
}

inline std::vector<int64_t> ReduceL2OutputShape(const ReduceL2Spec& spec) {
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

inline TestInputDef<float> MakeReduceL2InputDef(const ReduceL2Spec& spec) {
  if (spec.random_input) return TestInputDef<float>(spec.input_shape, false, spec.minimum, spec.maximum);
  const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
  return TestInputDef<float>(spec.input_shape, false, GetFloatDataInRange(spec.minimum, spec.maximum, static_cast<size_t>(count)));
}

// Shared by Session Snapshot and Accuracy; direct Snapshot owns its mock path
// and its separate CPU-reference builder in snapshot/reduce_op_test.cc.
inline GetTestModelFn BuildReduceL2Float(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", MakeReduceL2InputDef(spec));
    RecordReduceL2Input(builder);
    std::vector<std::string> inputs{"input"};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.MakeOutput("output");
    builder.AddNode("reduce", "ReduceL2", inputs, {"output"}, "", attrs);
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReduceL2QDQ(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& output_params) {
    const auto input_def = MakeReduceL2InputDef(spec);
    MakeTestInput<float>(builder, "input", input_def);
    const auto input_params = GetTestInputQuantParams<QType>(input_def);
    RecordReduceL2Input(builder);
    ASSERT_EQ(output_params.size(), 1u);
    ::testing::Test::RecordProperty("reduce_quantization", nlohmann::json{
                                                               {"input", {{"scale", input_params.scale}, {"zero_point", static_cast<int64_t>(input_params.zero_point)}}},
                                                               {"output", {{"scale", output_params[0].scale}, {"zero_point", static_cast<int64_t>(output_params[0].zero_point)}}}}
                                                               .dump());
    const auto input_qdq = AddQDQNodePair<QType>(builder, "qdq_in", "input", input_params.scale,
                                                 input_params.zero_point, spec.use_ms_domain_qdq);
    std::vector<std::string> inputs{input_qdq};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.AddNode("reduce", "ReduceL2", inputs, {"reduce_out"}, "", attrs);
    AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_out", "reduce_out", output_params[0].scale,
                                                 output_params[0].zero_point, spec.use_ms_domain_qdq);
  };
}

// All graph/Accuracy tiers derive output QDQ from their actual float reference.
// The caller supplies its model builder, keeping direct and session paths separate.
template <typename QType>
inline std::vector<QuantParams<QType>> GetReduceL2OutputQuantParams(const ReduceL2Spec& spec,
                                                                    const GetTestModelFn& build_reference) {
  ModelTestBuilder builder;
  build_reference(builder);
  const std::unordered_map<std::string, int> versions{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : versions) {
    auto* entry = builder.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  if (!builder.model_.SerializeToString(&model_data)) throw std::runtime_error("Cannot serialize ReduceL2 reference");
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model_data, "ReduceL2_reference", builder.feeds_, outputs);
  if (outputs.size() != 1u) throw std::runtime_error("ReduceL2 reference must have one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("ReduceL2 reference must be float32");
  const float* data = outputs[0].GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_float_reference", nlohmann::json(std::vector<float>(data, data + info.GetElementCount())).dump());
  return {GetDataQuantParams<QType>(gsl::span<const float>(data, info.GetElementCount()))};
}

inline GetTestModelFn BuildReduceL2SharedAxes() {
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

inline std::vector<const nlohmann::json*> ReduceNodes(const nlohmann::json& graph, const char* type) {
  std::vector<const nlohmann::json*> result;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type") == type) result.push_back(&node);
  }
  return result;
}

inline std::string ReduceInput(const nlohmann::json& node, size_t index = 0) {
  return node.at("input_names").at(index).get<std::string>();
}

inline std::string ReduceOutput(const nlohmann::json& node) {
  return node.at("output_names").at(0).get<std::string>();
}

// Framework FP32/BF16 conversion is allowed only along verified edges. It cannot hide a
// missing core node, wrong source, changed shape or quantized intermediate activation.
inline std::string ReduceSource(const nlohmann::json& graph, std::string name) {
  const auto converts = ReduceNodes(graph, "Convert");
  for (size_t depth = 0; depth <= converts.size(); ++depth) {
    bool found = false;
    for (const auto* node : converts) {
      if (ReduceOutput(*node) == name) {
        name = ReduceInput(*node);
        found = true;
        break;
      }
    }
    if (!found) return name;
  }
  ADD_FAILURE() << "Cycle in Convert nodes";
  return name;
}

inline void AssertReduceFloatTensor(const nlohmann::json& tensor, const std::vector<int64_t>& shape) {
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  const auto dtype = tensor.at("data_type").get<int>();
  EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
  EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(tensor.at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
}

inline void AssertReduceConversions(const nlohmann::json& graph) {
  const auto& tensors = graph.at("graph").at("tensors");
  for (const auto* node : ReduceNodes(graph, "Convert")) {
    ASSERT_EQ(node->at("input_names").size(), 1u);
    ASSERT_EQ(node->at("output_names").size(), 1u);
    const auto& input = tensors.at(ReduceInput(*node));
    const auto& output = tensors.at(ReduceOutput(*node));
    EXPECT_EQ(input.at("dims"), output.at("dims"));
    AssertReduceFloatTensor(input, input.at("dims").get<std::vector<int64_t>>());
    AssertReduceFloatTensor(output, input.at("dims").get<std::vector<int64_t>>());
    EXPECT_NE(input.at("data_type"), output.at("data_type"));
  }
}

inline void AssertReduceCore(const nlohmann::json& graph, const ReduceL2Spec& spec,
                             const nlohmann::json& multiply, const nlohmann::json& sum,
                             const nlohmann::json& root) {
  ASSERT_EQ(multiply.at("input_names").size(), 2u);
  ASSERT_EQ(multiply.at("output_names").size(), 1u);
  EXPECT_EQ(ReduceInput(multiply), ReduceInput(multiply, 1));
  ASSERT_EQ(sum.at("input_names").size(), 1u);
  ASSERT_EQ(sum.at("output_names").size(), 1u);
  ASSERT_EQ(root.at("input_names").size(), 1u);
  ASSERT_EQ(root.at("output_names").size(), 1u);
  EXPECT_EQ(ReduceSource(graph, ReduceInput(sum)), ReduceOutput(multiply));
  EXPECT_EQ(ReduceSource(graph, ReduceInput(root)), ReduceOutput(sum));
  const auto& axes = sum.at("tensor_params").at("axes");
  ASSERT_EQ(axes.size(), 1u);
  const auto& param = axes.begin().value();
  EXPECT_EQ(param.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(param.at("dims"), nlohmann::json(std::vector<size_t>{spec.axes.size()}));
  EXPECT_EQ(param.at("data"), nlohmann::json(spec.axes));
  EXPECT_EQ(sum.at("scalar_params").at("keep_dims").at(std::to_string(QNN_DATATYPE_BOOL_8)),
            spec.keepdims ? 1 : 0);
  const auto& tensors = graph.at("graph").at("tensors");
  AssertReduceFloatTensor(tensors.at(ReduceInput(multiply)), spec.input_shape);
  AssertReduceFloatTensor(tensors.at(ReduceOutput(multiply)), spec.input_shape);
  AssertReduceFloatTensor(tensors.at(ReduceOutput(sum)), ReduceL2OutputShape(spec));
  AssertReduceFloatTensor(tensors.at(ReduceOutput(root)), ReduceL2OutputShape(spec));
}

inline void AssertReduceQuantTensor(const nlohmann::json& tensor, const ReduceL2Spec& spec,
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
  const auto multiply = ReduceNodes(graph, "ElementWiseMultiply");
  const auto sum = ReduceNodes(graph, "ReduceSum");
  const auto root = ReduceNodes(graph, "ElementWiseSquareRoot");
  ASSERT_EQ(multiply.size(), 1u);
  ASSERT_EQ(sum.size(), 1u);
  ASSERT_EQ(root.size(), 1u);
  AssertReduceCore(graph, spec, *multiply[0], *sum[0], *root[0]);
  AssertReduceConversions(graph);
  const bool quantized = spec.qdq_dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  const auto quantize = ReduceNodes(graph, "Quantize");
  const auto dequantize = ReduceNodes(graph, "Dequantize");
  const size_t qdq_count = quantized ? (session ? 2u : 1u) : 0u;
  ASSERT_EQ(quantize.size(), qdq_count);
  ASSERT_EQ(dequantize.size(), qdq_count);
  EXPECT_EQ(graph.at("graph").at("nodes").size(), 3u + 2u * qdq_count + ReduceNodes(graph, "Convert").size());
  const auto& tensors = graph.at("graph").at("tensors");
  if (!quantized) {
    EXPECT_EQ(ReduceSource(graph, ReduceInput(*multiply[0])), "input");
    EXPECT_EQ(ReduceSource(graph, "output"), ReduceOutput(*root[0]));
    EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
    return;
  }
  const nlohmann::json* input_dq = nullptr;
  const nlohmann::json* output_q = nullptr;
  for (const auto* node : dequantize) {
    if (ReduceOutput(*node) == ReduceSource(graph, ReduceInput(*multiply[0]))) input_dq = node;
  }
  for (const auto* node : quantize) {
    if (ReduceSource(graph, ReduceInput(*node)) == ReduceOutput(*root[0])) output_q = node;
  }
  ASSERT_NE(input_dq, nullptr);
  ASSERT_NE(output_q, nullptr);
  AssertReduceQuantTensor(tensors.at(ReduceInput(*input_dq)), spec, spec.input_shape, input_scale, input_zp);
  AssertReduceQuantTensor(tensors.at(ReduceOutput(*output_q)), spec, ReduceL2OutputShape(spec), output_scale, output_zp);
  if (session) {
    const auto* input_q = quantize[0] == output_q ? quantize[1] : quantize[0];
    const auto* output_dq = dequantize[0] == input_dq ? dequantize[1] : dequantize[0];
    EXPECT_EQ(ReduceOutput(*input_q), ReduceInput(*input_dq));
    EXPECT_EQ(ReduceInput(*output_dq), ReduceOutput(*output_q));
    EXPECT_EQ(ReduceInput(*input_q), "input");
    EXPECT_EQ(ReduceOutput(*output_dq), graph_output_name);
    AssertReduceFloatTensor(tensors.at("input"), spec.input_shape);
    AssertReduceFloatTensor(tensors.at(graph_output_name), ReduceL2OutputShape(spec));
    EXPECT_EQ(tensors.at(ReduceInput(*input_q)).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at(ReduceOutput(*output_dq)).at("type"), QNN_TENSOR_TYPE_APP_READ);
  } else {
    EXPECT_EQ(ReduceInput(*input_dq), "input");
    EXPECT_EQ(ReduceOutput(*output_q), "output");
    EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  }
}

inline void AssertReduceL2SharedAxesGraph(const nlohmann::json& graph) {
  const auto multiply = ReduceNodes(graph, "ElementWiseMultiply");
  const auto sum = ReduceNodes(graph, "ReduceSum");
  const auto root = ReduceNodes(graph, "ElementWiseSquareRoot");
  const auto add = ReduceNodes(graph, "ElementWiseAdd");
  ASSERT_EQ(multiply.size(), 2u);
  ASSERT_EQ(sum.size(), 2u);
  ASSERT_EQ(root.size(), 2u);
  ASSERT_EQ(add.size(), 1u);
  EXPECT_EQ(graph.at("graph").at("nodes").size(), 7u + ReduceNodes(graph, "Convert").size());
  AssertReduceConversions(graph);
  std::vector<std::string> sources;
  std::vector<std::string> roots;
  const auto& spec = kReduceL2SharedAxesSpec.reduction;
  for (const auto* mul : multiply) {
    const nlohmann::json* matching_sum = nullptr;
    const nlohmann::json* matching_root = nullptr;
    for (const auto* s : sum) {
      if (ReduceSource(graph, ReduceInput(*s)) == ReduceOutput(*mul)) matching_sum = s;
    }
    ASSERT_NE(matching_sum, nullptr);
    for (const auto* r : root) {
      if (ReduceSource(graph, ReduceInput(*r)) == ReduceOutput(*matching_sum)) matching_root = r;
    }
    ASSERT_NE(matching_root, nullptr);
    AssertReduceCore(graph, spec, *mul, *matching_sum, *matching_root);
    sources.push_back(ReduceSource(graph, ReduceInput(*mul)));
    roots.push_back(ReduceOutput(*matching_root));
  }
  EXPECT_NE(sources[0], sources[1]);
  EXPECT_TRUE((sources[0] == "A" && sources[1] == "B") || (sources[0] == "B" && sources[1] == "A"));
  ASSERT_EQ(add[0]->at("input_names").size(), 2u);
  ASSERT_EQ(add[0]->at("output_names").size(), 1u);
  const auto first = ReduceSource(graph, ReduceInput(*add[0]));
  const auto second = ReduceSource(graph, ReduceInput(*add[0], 1));
  EXPECT_TRUE((first == roots[0] && second == roots[1]) || (first == roots[1] && second == roots[0]));
  EXPECT_EQ(ReduceSource(graph, "output"), ReduceOutput(*add[0]));
  const auto& tensors = graph.at("graph").at("tensors");
  EXPECT_EQ(tensors.at("A").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("B").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  AssertReduceFloatTensor(tensors.at("A"), spec.input_shape);
  AssertReduceFloatTensor(tensors.at("B"), spec.input_shape);
  AssertReduceFloatTensor(tensors.at("output"), ReduceL2OutputShape(spec));
}

}  // namespace test
}  // namespace onnxruntime
