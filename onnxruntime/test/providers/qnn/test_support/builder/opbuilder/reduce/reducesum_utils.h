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
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#endif

namespace onnxruntime::test {

inline TestInputDef<float> MakeReduceSumInput(const ReduceSumSpec& spec) {
  if (spec.input_kind == ReduceSumInputKind::Values) {
    return TestInputDef<float>(spec.input_shape, false, spec.input_values);
  }
  if (spec.input_kind == ReduceSumInputKind::EvenlySpaced) {
    const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(),
                                       int64_t{1}, std::multiplies<int64_t>{});
    return TestInputDef<float>(spec.input_shape, false,
                               GetFloatDataInRange(spec.input_min, spec.input_max, static_cast<size_t>(count)));
  }
  return TestInputDef<float>(spec.input_shape, false, spec.input_min, spec.input_max);
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeReduceSumAttributes(const ReduceSumSpec& spec,
                                                                           bool peer = false) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      MakeAttribute("keepdims", static_cast<int64_t>(peer ? false : spec.keepdims))};
  if (ReduceOpHasAxesInput("ReduceSum", spec.opset)) {
    attrs.push_back(MakeAttribute("noop_with_empty_axes", int64_t{0}));
  } else {
    attrs.push_back(MakeAttribute("axes", spec.axes));
  }
  return attrs;
}

inline ProviderOptions MakeReduceSumProviderOptions(const ReduceSumSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  if (spec.profile == ReduceSumProfile::Fp32AsFp16) {
    options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  }
  return options;
}

inline GetTestModelFn BuildReduceSumFp32Model(const ReduceSumSpec& spec) {
  return [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceSumInput(spec));
    std::vector<std::string> inputs{"input"};
    if (ReduceOpHasAxesInput("ReduceSum", spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.MakeOutput("output");
    model.AddNode("reduce", "ReduceSum", inputs, {"output"}, "", MakeReduceSumAttributes(spec));
    if (spec.shared_axes) {
      model.MakeOutput("output_peer");
      model.AddNode("reduce_peer", "ReduceSum", inputs, {"output_peer"}, "", MakeReduceSumAttributes(spec, true));
    }
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReduceSumQDQModel(const ReduceSumSpec& spec) {
  return [spec](ModelTestBuilder& model, std::vector<QuantParams<QType>>& output_params) {
    ASSERT_EQ(output_params.size(), spec.shared_axes ? 2u : 1u);
    const auto input = MakeReduceSumInput(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<QType>(input);
    const auto qdq_input = AddQDQNodePair<QType>(model, "qdq_in", "input", params.scale, params.zero_point);
    std::vector<std::string> inputs{qdq_input};
    if (ReduceOpHasAxesInput("ReduceSum", spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.AddNode("reduce", "ReduceSum", inputs, {"reduce_out"}, "", MakeReduceSumAttributes(spec));
    AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out", "reduce_out",
                                                 output_params[0].scale, output_params[0].zero_point);
    if (spec.shared_axes) {
      model.AddNode("reduce_peer", "ReduceSum", inputs, {"reduce_out_peer"}, "", MakeReduceSumAttributes(spec, true));
      AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out_peer", "reduce_out_peer",
                                                   output_params[1].scale, output_params[1].zero_point);
    }
  };
}

inline void AssertReduceSumNode(const nlohmann::json& graph, const ReduceSumSpec& spec,
                                const std::string& node_name, const std::string& input_name,
                                const std::string& output_name, const std::vector<int64_t>& output_shape,
                                uint32_t dtype, bool keepdims) {
  const auto& node = graph.at("nodes").at(node_name);
  AssertQnnGraphNode(node, "ReduceSum", {input_name}, {output_name});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at(input_name), spec.input_shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), output_shape, dtype);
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
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at("1288"), keepdims ? 1 : 0);
}

inline void AssertReduceSumGraph(const nlohmann::json& json, const ReduceSumSpec& spec, uint32_t dtype) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  AssertReduceSumNode(graph, spec, nodes.begin().key(), "input", "output", spec.output_shape, dtype, spec.keepdims);
}

template <typename QType>
inline void AssertReduceSumTensorQuantization(const nlohmann::json& tensor, const QuantParams<QType>& params) {
  const auto& quant = tensor.at("quant_params");
  EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
}

template <typename QType>
inline void AssertReduceSumQDQGraph(const nlohmann::json& graph, const ReduceSumSpec& spec,
                                    const QuantParams<QType>& input_params,
                                    const std::vector<QuantParams<QType>>& output_params) {
  const auto& qnn_graph = graph.at("graph");
  const auto& nodes = qnn_graph.at("nodes");
  const auto& tensors = qnn_graph.at("tensors");
  ASSERT_EQ(nodes.size(), spec.shared_axes ? 5u : 3u);
  ASSERT_EQ(output_params.size(), spec.shared_axes ? 2u : 1u);
  constexpr uint32_t dtype = std::is_same_v<QType, uint8_t> ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_SFIXED_POINT_8;
  AssertQnnGraphNode(nodes.at("qdq_in_q"), "Quantize", {"input"}, {"qdq_in_q_out"});
  AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, QNN_DATATYPE_FLOAT_32);
  AssertReduceSumTensorQuantization(tensors.at("qdq_in_q_out"), input_params);
  for (size_t i = 0; i < output_params.size(); ++i) {
    const std::string suffix = i == 0 ? "" : "_peer";
    const std::string prefix = "qdq_out" + suffix;
    const auto shape = i == 0 ? spec.output_shape : std::vector<int64_t>{2};
    AssertReduceSumNode(qnn_graph, spec, "reduce" + suffix, "qdq_in_q_out", prefix + "_q_out",
                        shape, dtype, i == 0 && spec.keepdims);
    AssertReduceSumTensorQuantization(tensors.at(prefix + "_q_out"), output_params[i]);
    AssertQnnGraphNode(nodes.at(prefix + "_dq"), "Dequantize", {prefix + "_q_out"}, {prefix + "_dq_out"});
    AssertQnnGraphTensor(tensors.at(prefix + "_dq_out"), shape, QNN_DATATYPE_FLOAT_32);
  }
}

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
inline void AssertReduceSumBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceSumSpec& spec, uint32_t dtype) {
  ASSERT_NO_FATAL_FAILURE(AssertReduceSumGraph(wrapper.GetQnnJSONGraph(), spec, dtype));
  // An axes initializer is translated into a parameter.
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

template <typename QType>
inline void AssertReduceSumQDQBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceSumSpec& spec,
                                           const QuantParams<QType>& input_params,
                                           const QuantParams<QType>& output_params) {
  const auto& graph = wrapper.GetQnnJSONGraph();
  constexpr uint32_t dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertReduceSumGraph(graph, spec, dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  AssertReduceSumTensorQuantization(tensors.at("input"), input_params);
  AssertReduceSumTensorQuantization(tensors.at("output"), output_params);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
}

inline void AssertReduceSumRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("output"));
}
#endif

}  // namespace onnxruntime::test
