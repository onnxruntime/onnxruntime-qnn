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
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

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

inline void AssertReduceMaxGraph(const nlohmann::json& graph, const ReduceMaxSpec& spec, uint32_t dtype) {
  AssertQnnReduceGraph(graph, "ReduceMax", spec.input_shape, spec.output_shape, spec.axes, dtype, spec.keepdims);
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
  AssertQnnTensorScaleOffset(tensors.at("qdq_in_q_out"), input_params.scale, -static_cast<int32_t>(input_params.zero_point));
  AssertQnnReduceNode(graph, "ReduceMax", "reduce", "qdq_in_q_out", "qdq_out_q_out",
                      spec.input_shape, spec.output_shape, spec.axes, dtype, spec.keepdims);
  AssertQnnTensorScaleOffset(tensors.at("qdq_out_q_out"), output_params[0].scale,
                             -static_cast<int32_t>(output_params[0].zero_point));
  AssertQnnGraphNode(nodes.at("qdq_out_dq"), "Dequantize", {"qdq_out_q_out"}, {"qdq_out_dq_out"});
  AssertQnnGraphTensor(tensors.at("qdq_out_dq_out"), spec.output_shape, QNN_DATATYPE_FLOAT_32);
}

}  // namespace onnxruntime::test
