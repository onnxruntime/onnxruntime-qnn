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

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {

// Shared input adapter: preserve the maintained legacy generator and value-range policy.
inline TestInputDef<float> MakeReduceInput(const ReduceSpec& spec) {
  if (spec.input_kind == ReduceInputKind::Values) {
    return TestInputDef<float>(spec.input_shape, false, spec.input_values);
  }
  if (spec.input_kind == ReduceInputKind::EvenlySpaced) {
    const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(),
                                       int64_t{1}, std::multiplies<int64_t>{});
    return TestInputDef<float>(spec.input_shape, false,
                               GetFloatDataInRange(spec.input_min, spec.input_max, static_cast<size_t>(count)));
  }
  return TestInputDef<float>(spec.input_shape, false, spec.input_min, spec.input_max);
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeReduceAttributes(const ReduceSpec& spec,
                                                                        bool peer = false) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      MakeAttribute("keepdims", static_cast<int64_t>(peer ? false : spec.keepdims))};
  if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
    attrs.push_back(MakeAttribute("noop_with_empty_axes", int64_t{0}));
  } else {
    attrs.push_back(MakeAttribute("axes", spec.axes));
  }
  return attrs;
}

inline ProviderOptions MakeReduceHtpProviderOptions(const ReduceSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  if (spec.profile == ReduceProfile::Fp32AsFp16) {
    options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  }
  return options;
}

inline GetTestModelFn BuildReduceFp32Model(const ReduceSpec& spec) {
  return [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceInput(spec));
    std::vector<std::string> inputs{"input"};
    if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.MakeOutput("output");
    model.AddNode("reduce", spec.op_type, inputs, {"output"}, "", MakeReduceAttributes(spec));
    if (spec.shared_axes) {
      model.MakeOutput("output_peer");
      model.AddNode("reduce_peer", spec.op_type, inputs, {"output_peer"}, "", MakeReduceAttributes(spec, true));
    }
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReduceQDQModel(const ReduceSpec& spec) {
  return [spec](ModelTestBuilder& model, std::vector<QuantParams<QType>>& output_params) {
    ASSERT_EQ(output_params.size(), spec.shared_axes ? 2u : 1u);
    const auto input = MakeReduceInput(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<QType>(input);
    const auto qdq_input = AddQDQNodePair<QType>(model, "qdq_in", "input", params.scale, params.zero_point);
    std::vector<std::string> inputs{qdq_input};
    if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.AddNode("reduce", spec.op_type, inputs, {"reduce_out"}, "", MakeReduceAttributes(spec));
    AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out", "reduce_out",
                                                 output_params[0].scale, output_params[0].zero_point);
    if (spec.shared_axes) {
      model.AddNode("reduce_peer", spec.op_type, inputs, {"reduce_out_peer"}, "", MakeReduceAttributes(spec, true));
      AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out_peer", "reduce_out_peer",
                                                   output_params[1].scale, output_params[1].zero_point);
    }
  };
}

// Graph tiers and Accuracy use the same reduction assertions.
// The numerical fallback therefore retains connectivity/metadata checks when a golden drifts.
inline void AssertReduceNode(const nlohmann::json& graph, const ReduceSpec& spec,
                             const std::string& node_name, const std::string& input_name,
                             const std::string& output_name, const std::vector<int64_t>& output_shape,
                             uint32_t dtype, bool keepdims) {
  const auto& node = graph.at("graph").at("nodes").at(node_name);
  AssertQnnGraphNode(node, spec.op_type, {input_name}, {output_name});
  const auto& tensors = graph.at("graph").at("tensors");
  AssertQnnGraphTensor(tensors.at(input_name), spec.input_shape, dtype);
  AssertQnnGraphTensor(tensors.at(output_name), output_shape, dtype);
  std::vector<int64_t> axes = spec.axes;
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
  const auto axes_param = axes_params.begin().value();
  EXPECT_EQ(axes_param.at("data"), nlohmann::json(axes));
  EXPECT_EQ(axes_param.at("dims"), nlohmann::json(std::vector<int64_t>{static_cast<int64_t>(axes.size())}));
  EXPECT_EQ(axes_param.at("data_type"), 0x0132u);  // UINT32
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at("1288"), keepdims ? 1 : 0);
}

template <typename QType>
inline void AssertReduceQuantization(const nlohmann::json& tensor, const QuantParams<QType>& params) {
  const auto& quant = tensor.at("quant_params");
  EXPECT_EQ(quant.at("definition"), 1);
  EXPECT_EQ(quant.at("encoding"), 0);
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
}

template <typename QType>
inline void AssertReduceQDQGraph(const nlohmann::json& graph, const ReduceSpec& spec,
                                 const QuantParams<QType>& input_params,
                                 const std::vector<QuantParams<QType>>& output_params) {
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  ASSERT_EQ(nodes.size(), spec.shared_axes ? 5u : 3u);
  ASSERT_EQ(output_params.size(), spec.shared_axes ? 2u : 1u);
  constexpr uint32_t dtype = std::is_same_v<QType, uint8_t> ? 0x0408u : 0x0308u;
  AssertQnnGraphNode(nodes.at("qdq_in_q"), "Quantize", {"input"}, {"qdq_in_q_out"});
  AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, 0x0232u);
  AssertReduceQuantization(tensors.at("qdq_in_q_out"), input_params);
  for (size_t i = 0; i < output_params.size(); ++i) {
    const std::string suffix = i == 0 ? "" : "_peer";
    const std::string prefix = "qdq_out" + suffix;
    const auto shape = i == 0 ? spec.output_shape : std::vector<int64_t>{2};
    AssertReduceNode(graph, spec, "reduce" + suffix, "qdq_in_q_out", prefix + "_q_out",
                     shape, dtype, i == 0 && spec.keepdims);
    AssertReduceQuantization(tensors.at(prefix + "_q_out"), output_params[i]);
    AssertQnnGraphNode(nodes.at(prefix + "_dq"), "Dequantize", {prefix + "_q_out"}, {prefix + "_dq_out"});
    AssertQnnGraphTensor(tensors.at(prefix + "_dq_out"), shape, 0x0232u);
  }
}

inline void AssertReduceGraph(const nlohmann::json& graph, const ReduceSpec& spec, uint32_t dtype) {
  const auto& nodes = graph.at("graph").at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  // The direct builder and full session generate different internal node names.
  AssertReduceNode(graph, spec, nodes.begin().key(), "input", "output", spec.output_shape, dtype, spec.keepdims);
}

}  // namespace test
}  // namespace onnxruntime
