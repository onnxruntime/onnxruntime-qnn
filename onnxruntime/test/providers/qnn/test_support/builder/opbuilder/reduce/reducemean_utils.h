// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "QnnTypes.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline void AssertReduceMeanParameters(const nlohmann::json& node,
                                       std::vector<int64_t> axes, size_t rank, bool keepdims) {
  for (auto& axis : axes) {
    if (axis < 0) axis += static_cast<int64_t>(rank);
  }
  std::sort(axes.begin(), axes.end());
  const auto& params = node.at("tensor_params").at("axes");
  ASSERT_EQ(params.size(), 1u);
  const auto& tensor = params.begin().value();
  EXPECT_EQ(tensor.at("data"), nlohmann::json(axes));
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(std::vector<size_t>{axes.size()}));
  EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at(std::to_string(QNN_DATATYPE_BOOL_8)),
            keepdims ? 1 : 0);
}

inline void AssertReduceMeanQuantization(const nlohmann::json& tensor, float scale, int32_t zero_point) {
  const auto& quant = tensor.at("quant_params");
  EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), -zero_point);
}

// A session emits Quantize -> ReduceMean -> Dequantize with float graph IO.
// Check connectivity and both quantization boundaries, not only tensor presence.
inline void AssertReduceMeanSessionBranch(const nlohmann::json& json,
                                          const std::string& suffix,
                                          const std::vector<int64_t>& input_shape,
                                          const std::vector<int64_t>& output_shape,
                                          const std::vector<int64_t>& axes, bool keepdims,
                                          uint32_t dtype, float input_scale, int32_t input_zp,
                                          float output_scale, int32_t output_zp) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const std::string input = "input" + suffix;
  const std::string quantized_input = "qdq_in" + suffix + "_q_out";
  const std::string quantized_output = "qdq_out" + suffix + "_q_out";
  const std::string output = "qdq_out" + suffix + "_dq_out";
  AssertQnnGraphNode(nodes.at("qdq_in" + suffix + "_q"), "Quantize", {input}, {quantized_input});
  const auto& reduce = nodes.at("reduce" + suffix);
  AssertQnnGraphNode(reduce, "ReduceMean", {quantized_input}, {quantized_output});
  AssertReduceMeanParameters(reduce, axes, input_shape.size(), keepdims);
  AssertQnnGraphNode(nodes.at("qdq_out" + suffix + "_dq"), "Dequantize", {quantized_output}, {output});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at(input), input_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(output), output_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(quantized_input), input_shape, dtype);
  AssertQnnGraphTensor(tensors.at(quantized_output), output_shape, dtype);
  AssertReduceMeanQuantization(tensors.at(quantized_input), input_scale, input_zp);
  AssertReduceMeanQuantization(tensors.at(quantized_output), output_scale, output_zp);
}

inline TestInputDef<float> MakeReduceMeanInput(const ReduceMeanSpec& spec) {
  return TestInputDef<float>(spec.shape, false, spec.data);
}
inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeReduceMeanAttributes(const ReduceMeanSpec& spec) {
  auto attrs = std::vector<ONNX_NAMESPACE::AttributeProto>{
      MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
  if (ReduceOpHasAxesInput("ReduceMean", spec.opset)) {
    attrs.push_back(MakeAttribute("noop_with_empty_axes", int64_t{0}));
  } else {
    attrs.push_back(MakeAttribute("axes", spec.axes));
  }
  return attrs;
}

// Preserve the legacy single-node float model and Q -> DQ -> ReduceMean -> Q -> DQ setup.
inline void BuildReduceMeanFp32Model(ModelTestBuilder& builder, const ReduceMeanSpec& spec) {
  MakeTestInput<float>(builder, "input", MakeReduceMeanInput(spec));
  std::vector<std::string> inputs{"input"};
  if (ReduceOpHasAxesInput("ReduceMean", spec.opset)) {
    builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    inputs.push_back("axes");
  }
  builder.MakeOutput("output");
  builder.AddNode("reduce", "ReduceMean", inputs, {"output"}, "", MakeReduceMeanAttributes(spec));
}

template <typename QType>
inline void BuildReduceMeanQDQModel(ModelTestBuilder& builder, const ReduceMeanSpec& spec,
                                    std::vector<QuantParams<QType>>& output_qparams) {
  ASSERT_EQ(output_qparams.size(), 1u);
  const auto input = MakeReduceMeanInput(spec);
  MakeTestInput<float>(builder, "input", input);
  const auto input_qparams = GetTestInputQuantParams<QType>(input);
  const auto dq_input = AddQDQNodePair<QType>(builder, "qdq_in", "input",
                                              input_qparams.scale, input_qparams.zero_point, false);
  std::vector<std::string> inputs{dq_input};
  if (ReduceOpHasAxesInput("ReduceMean", spec.opset)) {
    builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    inputs.push_back("axes");
  }
  builder.AddNode("reduce", "ReduceMean", inputs, {"reduce_out"}, "", MakeReduceMeanAttributes(spec));
  AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_out", "reduce_out",
                                               output_qparams[0].scale, output_qparams[0].zero_point, false);
}

template <typename QType>
inline void AssertReduceMeanSessionGraph(const nlohmann::json& graph, const ReduceMeanSpec& spec,
                                         const std::vector<QuantParams<QType>>& output_qparams) {
  ASSERT_EQ(output_qparams.size(), 1u);
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 3u);
  const auto dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceMeanInput(spec));
  AssertReduceMeanSessionBranch(graph, "", spec.shape, spec.output_shape,
                                spec.axes, spec.keepdims, dtype, input_params.scale, input_params.zero_point,
                                output_qparams[0].scale, output_qparams[0].zero_point);
}

inline ProviderOptions MakeReduceMeanProviderOptions() {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  return options;
}

}  // namespace test
}  // namespace onnxruntime
