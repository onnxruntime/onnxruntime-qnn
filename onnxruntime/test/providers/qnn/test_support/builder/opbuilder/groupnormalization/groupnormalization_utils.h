// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/test_support/builder/opbuilder/groupnormalization/groupnormalization_specs.h"

// The direct Snapshot uses internal QNN mock APIs. Only real-session
// callers need the full ORT model construction APIs.
#ifdef QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT
#include <memory>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"
#endif

namespace onnxruntime::test {

inline std::vector<int64_t> MakeGroupNormalizationChannelLastShape(const std::vector<int64_t>& shape) {
  std::vector<int64_t> channel_last{shape[0]};
  channel_last.insert(channel_last.end(), shape.begin() + 2, shape.end());
  channel_last.push_back(shape[1]);
  return channel_last;
}

inline void AssertGroupNormalizationGraph(const nlohmann::json& graph,
                                          const std::vector<int64_t>& shape,
                                          int64_t groups,
                                          float epsilon,
                                          bool quantized,
                                          const nlohmann::json*& norm) {
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  norm = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") != QNN_OP_GROUP_NORM) continue;
    ASSERT_EQ(norm, nullptr) << "Expected exactly one GroupNorm";
    norm = &node;
  }
  ASSERT_NE(norm, nullptr);
  const auto inputs = norm->at("input_names").get<std::vector<std::string>>();
  const auto outputs = norm->at("output_names").get<std::vector<std::string>>();
  ASSERT_EQ(inputs.size(), 3u);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_NE(inputs[1], inputs[2]);
  EXPECT_NE(inputs[0], inputs[1]);
  EXPECT_NE(inputs[0], inputs[2]);
  EXPECT_NE(inputs[0], outputs[0]);

  const auto& scalars = norm->at("scalar_params");
  EXPECT_EQ(scalars.at(QNN_OP_GROUP_NORM_PARAM_GROUP).at(std::to_string(QNN_DATATYPE_UINT_32)), groups);
  EXPECT_FLOAT_EQ(scalars.at(QNN_OP_GROUP_NORM_PARAM_EPSILON).at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(),
                  epsilon);

  const auto channel_last = MakeGroupNormalizationChannelLastShape(shape);
  const std::array<std::string, 4> names{inputs[0], inputs[1], inputs[2], outputs[0]};
  for (size_t i = 0; i < names.size(); ++i) {
    const bool is_affine = i == 1 || i == 2;
    const auto& tensor = tensors.at(names[i]);
    SCOPED_TRACE(names[i]);
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(is_affine ? std::vector<int64_t>{shape[1]} : channel_last));
    if (is_affine) {
      EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_STATIC);
    }
    const auto dtype = quantized ? (i == 2 ? QNN_DATATYPE_SFIXED_POINT_32 : QNN_DATATYPE_UFIXED_POINT_16)
                                 : QNN_DATATYPE_FLOAT_32;
    EXPECT_EQ(tensor.at("data_type"), dtype);
    EXPECT_EQ(tensor.at("quant_params").at("definition"),
              quantized ? QNN_DEFINITION_DEFINED : QNN_DEFINITION_UNDEFINED);
  }
}

inline void AssertGroupNormalizationFp32Boundaries(const nlohmann::json& graph,
                                                   const std::vector<int64_t>& shape,
                                                   const std::string& input,
                                                   const std::string& output) {
  const auto& tensors = graph.at("tensors");
  const std::array<std::string, 2> names{input, output};
  const std::array<Qnn_TensorType_t, 2> roles{QNN_TENSOR_TYPE_APP_WRITE, QNN_TENSOR_TYPE_APP_READ};
  for (size_t i = 0; i < names.size(); ++i) {
    const auto& tensor = tensors.at(names[i]);
    EXPECT_EQ(tensor.at("type"), roles[i]);
    EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    size_t count = 0;
    for (const auto& other : tensors) {
      count += other.at("type") == roles[i];
    }
    EXPECT_EQ(count, 1u);
  }
}

#ifdef QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT

inline void AssertGroupNormalizationLayoutEdges(const nlohmann::json& graph,
                                                const nlohmann::json& norm,
                                                const std::string& input,
                                                const std::string& output,
                                                size_t rank) {
  const auto norm_input = norm.at("input_names").at(0).get<std::string>();
  const auto norm_output = norm.at("output_names").at(0).get<std::string>();
  const std::array<std::vector<int64_t>, 2> permutations =
      rank == 3 ? std::array<std::vector<int64_t>, 2>{{{0, 2, 1}, {0, 2, 1}}}
                : std::array<std::vector<int64_t>, 2>{{{0, 2, 3, 1}, {0, 3, 1, 2}}};
  size_t transpose_count = 0;
  bool found_input = false;
  bool found_output = false;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") != QNN_OP_TRANSPOSE) continue;
    ++transpose_count;
    const auto& inputs = node.at("input_names");
    const auto& outputs = node.at("output_names");
    const auto& params = node.at("tensor_params").at(QNN_OP_TRANSPOSE_PARAM_PERM);
    ASSERT_EQ(params.size(), 1u);
    const auto& permutation = params.begin()->at("data");
    if (inputs == nlohmann::json::array({input}) && outputs == nlohmann::json::array({norm_input})) {
      EXPECT_FALSE(found_input);
      found_input = true;
      EXPECT_EQ(permutation, nlohmann::json(permutations[0]));
    } else {
      EXPECT_EQ(inputs, nlohmann::json::array({norm_output}));
      EXPECT_EQ(outputs, nlohmann::json::array({output}));
      EXPECT_FALSE(found_output);
      found_output = true;
      EXPECT_EQ(permutation, nlohmann::json(permutations[1]));
    }
  }
  EXPECT_EQ(transpose_count, 2u);
  EXPECT_TRUE(found_input);
  EXPECT_TRUE(found_output);
}

inline ProviderOptions MakeGroupNormalizationQDQU16ProviderOptions() {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#ifdef __linux__
  options["htp_arch"] = "73";
#endif
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  return options;
}

inline std::array<TestInputDef<float>, 3> MakeGroupNormalizationQDQU16Inputs() {
  const std::vector<int64_t> affine_shape{kGroupNormalizationQDQU16Shape[1]};
  return {TestInputDef<float>{kGroupNormalizationQDQU16Shape, false,
                              kGroupNormalizationQDQU16InputMin, kGroupNormalizationQDQU16InputMax},
          TestInputDef<float>{affine_shape, true, kGroupNormalizationQDQU16ScaleMin, kGroupNormalizationQDQU16ScaleMax},
          TestInputDef<float>{affine_shape, true, kGroupNormalizationQDQU16BiasMin, kGroupNormalizationQDQU16BiasMax}};
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeGroupNormalizationAttributes(int64_t groups, float epsilon) {
  return {MakeAttribute("num_groups", groups), MakeAttribute("epsilon", epsilon)};
}

inline void AddGroupNormalizationNode(ModelTestBuilder& builder,
                                      const std::vector<std::string>& inputs,
                                      int64_t groups,
                                      float epsilon) {
  builder.AddNode("group_norm", "GroupNormalization", inputs, {"Y"}, "",
                  MakeGroupNormalizationAttributes(groups, epsilon));
}

inline GetTestModelFn BuildGroupNormalizationFp32Model(const GroupNormalizationFloatSpec& spec) {
  return [&spec](ModelTestBuilder& builder) {
    MakeTestInput(builder, "X", TestInputDef<float>{spec.shape, false, spec.input});
    const std::vector<int64_t> affine_shape{spec.shape[1]};
    MakeTestInput(builder, "scale", TestInputDef<float>{affine_shape, true, spec.scale});
    MakeTestInput(builder, "bias", TestInputDef<float>{affine_shape, true, spec.bias});
    AddGroupNormalizationNode(builder, {"X", "scale", "bias"}, spec.groups, spec.epsilon);
    builder.MakeOutput<float>("Y", spec.shape);
  };
}

inline GetTestModelFn BuildGroupNormalizationFp32ReferenceModel() {
  const auto inputs = MakeGroupNormalizationQDQU16Inputs();
  const auto attrs = MakeGroupNormalizationAttributes(kGroupNormalizationQDQU16Groups, kGroupNormalizationDefaultEpsilon);
  return BuildOpTestCase<float>("group_norm", "GroupNormalization",
                                {inputs[0], inputs[1], inputs[2]}, {}, attrs);
}

inline GetTestQDQModelFn<uint16_t> BuildGroupNormalizationQDQU16Model(
    std::vector<QuantParams<uint16_t>>* observed_output_params = nullptr) {
  return [observed_output_params](ModelTestBuilder& builder, std::vector<QuantParams<uint16_t>>& output_qparams) {
    ASSERT_EQ(output_qparams.size(), 1u);
    if (observed_output_params != nullptr) {
      *observed_output_params = output_qparams;
    }
    const auto [input, scale, bias] = MakeGroupNormalizationQDQU16Inputs();
    MakeTestInput(builder, "X", input);
    const auto input_params = GetTestInputQuantParams<uint16_t>(input);
    const auto input_dq = AddQDQNodePair<uint16_t>(builder, "qdq_input", "X", input_params.scale,
                                                   input_params.zero_point, /*use_ms_domain=*/false);

    MakeTestInput(builder, "scale", scale);
    const auto scale_params = GetTestInputQuantParams<uint16_t>(scale);
    const auto scale_dq = AddQDQNodePair<uint16_t>(builder, "qdq_scale", "scale", scale_params.scale,
                                                   scale_params.zero_point, /*use_ms_domain=*/false);

    // Preserve the original integer bias sampling and the X*scale quantization step.
    const auto bias_dq = MakeTestQDQBiasInput(builder, "bias", bias, input_params.scale * scale_params.scale,
                                              /*use_contrib_qdq=*/false);
    auto* output = builder.model_.mutable_graph()->add_value_info();
    output->set_name("Y");
    auto* type = output->mutable_type()->mutable_tensor_type();
    type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    for (const auto dim : input.GetShape()) {
      type->mutable_shape()->add_dim()->set_dim_value(dim);
    }

    AddGroupNormalizationNode(builder, {input_dq, scale_dq, bias_dq},
                              kGroupNormalizationQDQU16Groups, kGroupNormalizationDefaultEpsilon);
    AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "qdq_output", "Y", output_qparams[0].scale,
                                                    output_qparams[0].zero_point, /*use_ms_domain=*/false);
  };
}

inline GetTestModelFn BuildGroupNormalizationQDQU16SessionModel(std::vector<QuantParams<uint16_t>>& output_params) {
  return [&output_params](ModelTestBuilder& qdq_builder) {
    // Run only the legacy CPU FP32 reference here. The Session Snapshot
    // constructs the real QNN session but does not run QNN inference.
    std::unique_ptr<ModelAndBuilder> reference;
    CreateModelInMemory(reference, BuildGroupNormalizationFp32ReferenceModel(), kGroupNormalizationOpset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(reference->model_data, "groupnormalization_snapshot_f32", reference->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(info.GetShape(), kGroupNormalizationQDQU16Shape);
    output_params = {GetDataQuantParams<uint16_t>({outputs[0].GetTensorData<float>(), info.GetElementCount()})};
    BuildGroupNormalizationQDQU16Model()(qdq_builder, output_params);
  };
}

inline void AssertGroupNormalizationQDQU16Graph(const nlohmann::json& root, QuantParams<uint16_t> output_params) {
  const auto& graph = root.at("graph");
  const auto& shape = kGroupNormalizationQDQU16Shape;
  const nlohmann::json* norm = nullptr;
  ASSERT_NO_FATAL_FAILURE(AssertGroupNormalizationGraph(graph, shape, kGroupNormalizationQDQU16Groups,
                                                        kGroupNormalizationDefaultEpsilon, true, norm));

  const nlohmann::json* q = nullptr;
  const nlohmann::json* dq = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == QNN_OP_QUANTIZE) {
      ASSERT_EQ(q, nullptr);
      q = &node;
    } else if (node.at("type") == QNN_OP_DEQUANTIZE) {
      ASSERT_EQ(dq, nullptr);
      dq = &node;
    }
  }
  ASSERT_NE(q, nullptr);
  ASSERT_NE(dq, nullptr);
  EXPECT_EQ(graph.at("nodes").size(), 5u);
  EXPECT_EQ(q->at("input_names"), nlohmann::json::array({"X"}));
  EXPECT_EQ(dq->at("output_names"), nlohmann::json::array({"qdq_output_dq_out"}));
  ASSERT_EQ(q->at("output_names").size(), 1u);
  ASSERT_EQ(dq->at("input_names").size(), 1u);
  const auto q_out = q->at("output_names").at(0).get<std::string>();
  const auto dq_in = dq->at("input_names").at(0).get<std::string>();
  AssertGroupNormalizationLayoutEdges(graph, *norm, q_out, dq_in, shape.size());
  AssertGroupNormalizationFp32Boundaries(graph, shape, "X", "qdq_output_dq_out");

  const auto defs = MakeGroupNormalizationQDQU16Inputs();
  const auto input_params = GetTestInputQuantParams<uint16_t>(defs[0]);
  const auto scale_params = GetTestInputQuantParams<uint16_t>(defs[1]);
  const auto& input_names = norm->at("input_names");
  const auto norm_out = norm->at("output_names").at(0).get<std::string>();
  const std::array<std::string, 6> names{q_out, input_names.at(0).get<std::string>(),
                                         input_names.at(1).get<std::string>(), input_names.at(2).get<std::string>(),
                                         norm_out, dq_in};
  const std::array<float, 6> scales{input_params.scale, input_params.scale, scale_params.scale,
                                    input_params.scale * scale_params.scale, output_params.scale, output_params.scale};
  const std::array<int32_t, 6> zero_points{input_params.zero_point, input_params.zero_point, scale_params.zero_point,
                                           0, output_params.zero_point, output_params.zero_point};
  for (size_t i = 0; i < names.size(); ++i) {
    SCOPED_TRACE(names[i]);
    const auto& tensor = graph.at("tensors").at(names[i]);
    EXPECT_EQ(tensor.at("data_type"), i == 3 ? QNN_DATATYPE_SFIXED_POINT_32 : QNN_DATATYPE_UFIXED_POINT_16);
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    ASSERT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scales[i]);
    EXPECT_EQ(params.at("scale_offset").at("offset"), -zero_points[i]);
  }
  EXPECT_EQ(graph.at("tensors").at(q_out).at("dims"), nlohmann::json(shape));
  EXPECT_EQ(graph.at("tensors").at(dq_in).at("dims"), nlohmann::json(shape));
}

#endif  // QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT

}  // namespace onnxruntime::test
