// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline void AssertReduceMinNode(const nlohmann::json& node, const std::string& input_name,
                                const std::string& output_name, const std::vector<int64_t>& axes,
                                bool keepdims) {
  AssertQnnGraphNode(node, "ReduceMin", {input_name}, {output_name});
  const auto& axes_params = node.at("tensor_params").at("axes");
  ASSERT_EQ(axes_params.size(), 1u);
  const auto& axes_tensor = axes_params.begin().value();
  AssertQnnGraphTensor(axes_tensor, {static_cast<int64_t>(axes.size())}, 0x0132);  // UINT32
  EXPECT_EQ(axes_tensor.at("data"), nlohmann::json(axes));
  const auto& keep_dims = node.at("scalar_params").at("keep_dims");
  ASSERT_EQ(keep_dims.size(), 1u);
  EXPECT_EQ(keep_dims.begin().key(), "1288");  // BOOL8 (0x0508)
  EXPECT_EQ(keep_dims.begin().value(), keepdims ? 1 : 0);
}

inline void AssertReduceMinGraph(const nlohmann::json& json, const ReduceMinSpec& spec,
                                 uint32_t dtype, float input_scale = 0.0f, int32_t input_zp = 0,
                                 float output_scale = 0.0f, int32_t output_zp = 0) {
  const bool quantized = spec.profile != ReduceMinProfile::Float;
  const std::string input_name = quantized ? "qdq_in_q_out" : "input";
  const std::string output_name = quantized ? "qdq_out_q_out" : "output";
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  if (quantized) {
    // offload_graph_io_quantization=0 keeps graph-IO Q/DQ in the QNN graph.
    // The target's QDQ unit absorbs its adjacent DQ/Q, leaving Q -> MIN -> DQ.
    ASSERT_EQ(nodes.size(), 3u);
    AssertQnnGraphNode(nodes.at("qdq_in_q"), "Quantize", {"input"}, {input_name});
    AssertReduceMinNode(nodes.at("reduce"), input_name, output_name, spec.axes, spec.keepdims);
    AssertQnnGraphNode(nodes.at("qdq_out_dq"), "Dequantize", {output_name}, {"qdq_out_dq_out"});
    AssertQnnGraphTensor(graph.at("tensors").at("input"), spec.input_shape, 0x0232);  // FLOAT32
    AssertQnnGraphTensor(graph.at("tensors").at("qdq_out_dq_out"), spec.output_shape, 0x0232);
    EXPECT_EQ(graph.at("tensors").at("input").at("type"), 0);           // APP_WRITE
    EXPECT_EQ(graph.at("tensors").at("qdq_out_dq_out").at("type"), 1);  // APP_READ
  } else {
    ASSERT_EQ(nodes.size(), 1u);
    AssertReduceMinNode(nodes.begin().value(), input_name, output_name, spec.axes, spec.keepdims);
  }
  const auto& input = graph.at("tensors").at(input_name);
  const auto& output = graph.at("tensors").at(output_name);
  AssertQnnGraphTensor(input, spec.input_shape, dtype);
  AssertQnnGraphTensor(output, spec.output_shape, dtype);
  if (quantized) {
    EXPECT_EQ(input.at("type"), 3);  // NATIVE
    EXPECT_EQ(output.at("type"), 3);
    const auto& in_encoding = input.at("quant_params").at("scale_offset");
    const auto& out_encoding = output.at("quant_params").at("scale_offset");
    EXPECT_FLOAT_EQ(in_encoding.at("scale").get<float>(), input_scale);
    EXPECT_EQ(in_encoding.at("offset"), -input_zp);
    EXPECT_FLOAT_EQ(out_encoding.at("scale").get<float>(), output_scale);
    EXPECT_EQ(out_encoding.at("offset"), -output_zp);
  }
}

// Keep this header usable with both the internal Component API and public
// session API. Instantiate maintained common helpers only in public-API TUs.
template <typename InputDef>
inline InputDef MakeReduceMinInput(const ReduceMinSpec& spec) {
  if (spec.data.empty()) return InputDef(spec.input_shape, false, -10.0f, 10.0f);
  return InputDef(spec.input_shape, false, spec.data);
}

template <typename ModelBuilder>
inline void BuildReduceMinNode(ModelBuilder& builder, const ReduceMinSpec& spec,
                               const std::string& data_name, const std::string& output_name) {
  std::vector<std::string> inputs{data_name};
  auto attrs = std::vector{builder.MakeScalarAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
  if (spec.opset >= 18) {
    builder.template MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    inputs.push_back("axes");
    attrs.push_back(builder.MakeScalarAttribute("noop_with_empty_axes", int64_t{0}));
  } else {
    attrs.push_back(builder.MakeIntsAttribute("axes", spec.axes));
  }
  builder.AddNode("reduce", "ReduceMin", inputs, {output_name}, "", attrs);
}

template <typename InputDef>
inline auto BuildReduceMinFp32Model(const ReduceMinSpec& spec, const InputDef& input) {
  return [spec, input](auto& builder) {
    MakeTestInput(builder, "input", input);
    builder.MakeOutput("output");
    BuildReduceMinNode(builder, spec, "input", "output");
  };
}

template <typename InputDef, typename Params>
inline auto BuildReduceMinQDQModel(const ReduceMinSpec& spec, const InputDef& input,
                                   const Params& input_params) {
  return [spec, input, input_params](auto& builder, std::vector<Params>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    EXPECT_EQ(builder.rand_gen_.GetRandomSeed(), 2345u);
    MakeTestInput(builder, "input", input);
    const auto input_qdq = AddQDQNodePair(builder, "qdq_in", "input", input_params.scale,
                                          input_params.zero_point, false);
    BuildReduceMinNode(builder, spec, input_qdq, "reduce_out");
    // TestQDQModelAccuracy computes these from real CPU FP32 outputs. ReduceMin
    // does not preserve the input range; never substitute input_params here.
    AddQDQNodePairWithOutputAsGraphOutput(builder, "qdq_out", "reduce_out", output_params[0].scale,
                                          output_params[0].zero_point, false);

    // All parity scenarios reduce every axis. Independently check the actual
    // input minimum and the CPU-derived output encoding, including signed ZP.
    const auto& feed = builder.feeds_.at("input");
    const auto count = feed.GetTensorTypeAndShapeInfo().GetElementCount();
    const auto* values = feed.template GetTensorData<float>();
    ASSERT_GT(count, 0u);
    const float minimum = *std::min_element(values, values + count);
    const auto expected = Params::Compute(minimum, minimum);
    EXPECT_FLOAT_EQ(output_params[0].scale, expected.scale);
    EXPECT_EQ(output_params[0].zero_point, expected.zero_point);
  };
}

}  // namespace test
}  // namespace onnxruntime
