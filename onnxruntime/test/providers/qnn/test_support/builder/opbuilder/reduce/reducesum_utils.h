// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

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

inline void AssertReduceSumGraph(const nlohmann::json& graph, const ReduceSumSpec& spec, uint32_t dtype) {
  AssertQnnReduceGraph(graph, "ReduceSum", spec.input_shape, spec.output_shape, spec.axes, dtype, spec.keepdims);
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
  AssertQnnTensorScaleOffset(tensors.at("qdq_in_q_out"), input_params.scale, -static_cast<int32_t>(input_params.zero_point));
  for (size_t i = 0; i < output_params.size(); ++i) {
    const std::string suffix = i == 0 ? "" : "_peer";
    const std::string prefix = "qdq_out" + suffix;
    const auto shape = i == 0 ? spec.output_shape : std::vector<int64_t>{2};
    AssertQnnReduceNode(qnn_graph, "ReduceSum", "reduce" + suffix, "qdq_in_q_out", prefix + "_q_out",
                        spec.input_shape, shape, spec.axes, dtype, i == 0 && spec.keepdims);
    AssertQnnTensorScaleOffset(tensors.at(prefix + "_q_out"), output_params[i].scale,
                               -static_cast<int32_t>(output_params[i].zero_point));
    AssertQnnGraphNode(nodes.at(prefix + "_dq"), "Dequantize", {prefix + "_q_out"}, {prefix + "_dq_out"});
    AssertQnnGraphTensor(tensors.at(prefix + "_dq_out"), shape, QNN_DATATYPE_FLOAT_32);
  }
}

}  // namespace onnxruntime::test
