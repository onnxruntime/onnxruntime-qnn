// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#endif

namespace onnxruntime::test {

inline TestInputDef<float> MakeReduceMaxInput(const ReduceMaxSpec& spec) {
  if (spec.profile == ReduceMaxProfile::S8) {
    const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(),
                                       int64_t{1}, std::multiplies<int64_t>{});
    return TestInputDef<float>(spec.input_shape, false,
                               GetFloatDataInRange(-10.0f, 10.0f, static_cast<size_t>(count)));
  }
  return TestInputDef<float>(spec.input_shape, false, -10.0f, 10.0f);
}

inline void AddReduceMaxNode(ModelTestBuilder& model, const ReduceMaxSpec& spec,
                             const std::string& input, const std::string& output) {
  std::vector<std::string> inputs{input};
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
  if (ReduceOpHasAxesInput("ReduceMax", spec.opset)) {
    attrs.push_back(MakeAttribute("noop_with_empty_axes", int64_t{0}));
    model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    inputs.push_back("axes");
  } else {
    attrs.push_back(MakeAttribute("axes", spec.axes));
  }
  model.AddNode("reduce", "ReduceMax", inputs, {output}, "", attrs);
}

inline GetTestModelFn BuildReduceMaxFp32Model(const ReduceMaxSpec& spec) {
  return [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceMaxInput(spec));
    model.MakeOutput("output");
    AddReduceMaxNode(model, spec, "input", "output");
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReduceMaxQDQModel(const ReduceMaxSpec& spec) {
  return [spec](ModelTestBuilder& model, std::vector<QuantParams<QType>>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    const auto input = MakeReduceMaxInput(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<QType>(input);
    const auto qdq_input = AddQDQNodePair<QType>(model, "qdq_in", "input", params.scale, params.zero_point);
    AddReduceMaxNode(model, spec, qdq_input, "reduce_out");
    AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out", "reduce_out",
                                                 output_params[0].scale, output_params[0].zero_point);
  };
}

inline ProviderOptions MakeReduceMaxProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

inline void AssertReduceMaxNode(const nlohmann::json& graph, const ReduceMaxSpec& spec,
                                const std::string& node_name, const std::string& input_name,
                                const std::string& output_name, uint32_t dtype) {
  const auto& node = graph.at("nodes").at(node_name);
  AssertQnnGraphNode(node, "ReduceMax", {input_name}, {output_name});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at(input_name), spec.input_shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), spec.output_shape, dtype);
  auto axes = spec.axes;
  if (axes.empty()) {
    axes.resize(spec.input_shape.size());
    std::iota(axes.begin(), axes.end(), int64_t{0});
  } else {
    for (auto& axis : axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
    }
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
  }
  const auto& axes_params = node.at("tensor_params").at("axes");
  ASSERT_EQ(axes_params.size(), 1u);
  const auto& axes_param = axes_params.begin().value();
  EXPECT_EQ(axes_param.at("data"), nlohmann::json(axes));
  EXPECT_EQ(axes_param.at("dims"), nlohmann::json(std::vector<int64_t>{static_cast<int64_t>(axes.size())}));
  EXPECT_EQ(axes_param.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at("1288"), spec.keepdims ? 1 : 0);
}

inline void AssertReduceMaxGraph(const nlohmann::json& json, const ReduceMaxSpec& spec, uint32_t dtype) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  AssertReduceMaxNode(graph, spec, nodes.begin().key(), "input", "output", dtype);
}

template <typename QType>
inline void AssertReduceMaxTensorQuantization(const nlohmann::json& tensor, const QuantParams<QType>& params) {
  const auto& quant = tensor.at("quant_params");
  EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
}

template <typename QType>
inline void AssertReduceMaxQDQGraph(const nlohmann::json& json, const ReduceMaxSpec& spec,
                                    const QuantParams<QType>& input_params,
                                    const std::vector<QuantParams<QType>>& output_params) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(nodes.size(), 3u);
  ASSERT_EQ(output_params.size(), 1u);
  constexpr auto dtype = std::is_same_v<QType, uint8_t> ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_SFIXED_POINT_8;
  AssertQnnGraphNode(nodes.at("qdq_in_q"), "Quantize", {"input"}, {"qdq_in_q_out"});
  AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, QNN_DATATYPE_FLOAT_32);
  AssertReduceMaxTensorQuantization(tensors.at("qdq_in_q_out"), input_params);
  AssertReduceMaxNode(graph, spec, "reduce", "qdq_in_q_out", "qdq_out_q_out", dtype);
  AssertReduceMaxTensorQuantization(tensors.at("qdq_out_q_out"), output_params[0]);
  AssertQnnGraphNode(nodes.at("qdq_out_dq"), "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
  AssertQnnGraphTensor(tensors.at("qdq_out_dq_out"), spec.output_shape, QNN_DATATYPE_FLOAT_32);
}

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
inline void AssertReduceMaxBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceMaxSpec& spec, uint32_t dtype) {
  ASSERT_NO_FATAL_FAILURE(AssertReduceMaxGraph(wrapper.GetQnnJSONGraph(), spec, dtype));
  // An axes initializer is translated into a parameter.
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

template <typename QType>
inline void AssertReduceMaxQDQBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceMaxSpec& spec,
                                           const QuantParams<QType>& input_params,
                                           const QuantParams<QType>& output_params) {
  const auto& graph = wrapper.GetQnnJSONGraph();
  constexpr uint32_t dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertReduceMaxGraph(graph, spec, dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  AssertReduceMaxTensorQuantization(tensors.at("input"), input_params);
  AssertReduceMaxTensorQuantization(tensors.at("output"), output_params);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
}

inline void AssertReduceMaxRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("output"));
}
#endif

}  // namespace onnxruntime::test
