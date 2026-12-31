// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/non_max_suppression_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {

// Use the same inputs and initializer order for Accuracy and Session Snapshot.
inline GetTestModelFn BuildNonMaxSuppressionModel(NmsProfile profile) {
  return [profile](ModelTestBuilder& builder) {
    builder.MakeInput<float>("boxes", {1, 4, 4}, kNmsHtpBoxes);
    builder.MakeInput<float>("scores", {1, 1, 4}, kNmsHtpScores);
    std::string boxes = "boxes";
    std::string scores = "scores";
    if (profile == NmsProfile::Uint8) {
      boxes = AddQDQNodePair<uint8_t>(builder, "qdq_boxes", boxes, kNmsBoxesScale, 0);
      scores = AddQDQNodePair<uint8_t>(builder, "qdq_scores", scores, kNmsScoresScale, 0);
    } else if (profile == NmsProfile::Uint16) {
      boxes = AddQDQNodePair<uint16_t>(builder, "qdq_boxes", boxes, kNmsBoxesScale, 0, true);
      scores = AddQDQNodePair<uint16_t>(builder, "qdq_scores", scores, kNmsScoresScale, 0, true);
    }
    builder.MakeInitializer<int64_t>("max_output_boxes", {}, {2});
    builder.MakeInitializer<float>("iou_threshold", {}, {0.5f});
    builder.MakeInitializer<float>("score_threshold", {}, {0.0f});
    builder.AddNode("nms_node", "NonMaxSuppression",
                    {boxes, scores, "max_output_boxes", "iou_threshold", "score_threshold"},
                    {"selected_indices"}, kOnnxDomain,
                    {MakeAttribute("center_point_box", int64_t{0})});
    builder.MakeOutput<int64_t>("selected_indices", std::vector<int64_t>{2, 3});
  };
}

// Shared by mock translation, real session snapshots and numerical fallback.
// Locate nodes by type so legal backend-inserted input conversions remain visible.
inline void AssertNonMaxSuppressionGraph(const nlohmann::json& json, const NmsTranslationSpec& spec,
                                         bool graph_output = true, NmsProfile profile = NmsProfile::Float) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* nms = nullptr;
  const nlohmann::json* cast = nullptr;
  size_t nms_count = 0;
  size_t cast_count = 0;
  size_t quantize_count = 0;
  size_t dequantize_count = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_NON_MAX_SUPPRESSION) {
      nms = &node;
      ++nms_count;
    }
    if (node.at("type") == QNN_OP_CAST) {
      cast = &node;
      ++cast_count;
    }
    if (node.at("type") == QNN_OP_QUANTIZE) ++quantize_count;
    if (node.at("type") == QNN_OP_DEQUANTIZE) ++dequantize_count;
  }
  ASSERT_EQ(nms_count, 1u);
  ASSERT_NE(nms, nullptr);
  ASSERT_EQ(cast_count, graph_output ? 1u : 0u);
  // Float has no Q/DQ. Quantized profiles have only the two input pairs,
  // so an extra output Quantize cannot pass the Accuracy fallback checks.
  EXPECT_EQ(quantize_count, profile == NmsProfile::Float ? 0u : 2u);
  EXPECT_EQ(dequantize_count, profile == NmsProfile::Float ? 0u : 2u);
  const auto inputs = nms->at("input_names").get<std::vector<std::string>>();
  const auto outputs = nms->at("output_names").get<std::vector<std::string>>();
  ASSERT_EQ(inputs.size(), 2u);   // Optional scalar inputs must be QNN params.
  ASSERT_EQ(outputs.size(), 2u);  // Selected indices and required valid-count sink.
  const auto& params = nms->at("scalar_params");
  ASSERT_EQ(params.size(), 3u);  // center_point_box must be omitted.
  EXPECT_FLOAT_EQ(params.at(QNN_OP_NON_MAX_SUPPRESSION_PARAM_IOU_THRESHOLD)
                      .at(std::to_string(QNN_DATATYPE_FLOAT_32))
                      .get<float>(),
                  spec.iou);
  EXPECT_FLOAT_EQ(params.at(QNN_OP_NON_MAX_SUPPRESSION_PARAM_SCORE_THRESHOLD)
                      .at(std::to_string(QNN_DATATYPE_FLOAT_32))
                      .get<float>(),
                  spec.score);
  EXPECT_EQ(params.at(QNN_OP_NON_MAX_SUPPRESSION_PARAM_MAX_BOXES_SELECTED)
                .at(std::to_string(QNN_DATATYPE_UINT_32))
                .get<uint32_t>(),
            spec.max_boxes);
  EXPECT_TRUE(nms->at("tensor_params").empty());
  const std::vector<int64_t> padded{spec.boxes_shape[0] * spec.scores_shape[1] * spec.max_boxes, 3};
  const auto& indices = tensors.at(outputs[0]);
  AssertQnnGraphTensor(indices, padded, QNN_DATATYPE_INT_32);
  EXPECT_EQ(indices.at("type"), QNN_TENSOR_TYPE_NATIVE);
  const auto& count = tensors.at(outputs[1]);
  AssertQnnGraphTensor(count, {spec.boxes_shape[0]}, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(count.at("type"), QNN_TENSOR_TYPE_NATIVE);
  EXPECT_EQ(indices.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(count.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  if (graph_output) {
    ASSERT_NE(cast, nullptr);
    const auto cast_outputs = cast->at("output_names").get<std::vector<std::string>>();
    ASSERT_EQ(cast_outputs.size(), 1u);
    AssertQnnGraphNode(*cast, QNN_OP_CAST, {outputs[0]}, cast_outputs);
    const auto& output = tensors.at(cast_outputs[0]);
    AssertQnnGraphTensor(output, padded, QNN_DATATYPE_INT_64);
    EXPECT_EQ(output.at("type"), QNN_TENSOR_TYPE_APP_READ);
    EXPECT_EQ(output.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
  if (profile == NmsProfile::Float) {
    EXPECT_EQ(inputs, (std::vector<std::string>{"boxes", "scores"}));
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = tensors.at(inputs[i]);
    const auto& input_shape = i == 0 ? spec.boxes_shape : spec.scores_shape;
    if (profile == NmsProfile::Float) {
      AssertQnnGraphTensor(tensor, input_shape, QNN_DATATYPE_FLOAT_32);
      EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    } else {
      EXPECT_EQ(tensor.at("dims"), nlohmann::json(input_shape));
      const auto dtype = tensor.at("data_type").get<uint32_t>();
      EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
      // NMS is not selected as a QDQ group on this base. The complete legacy
      // model lowers to separate Quantize -> Dequantize -> NMS nodes.
      const nlohmann::json* dq = nullptr;
      for (const auto& node : nodes) {
        if (node.at("output_names") == nlohmann::json(std::vector<std::string>{inputs[i]})) {
          ASSERT_EQ(dq, nullptr);
          dq = &node;
        }
      }
      ASSERT_NE(dq, nullptr);
      EXPECT_EQ(dq->at("type"), QNN_OP_DEQUANTIZE);
      const auto quant_inputs = dq->at("input_names").get<std::vector<std::string>>();
      ASSERT_EQ(quant_inputs.size(), 1u);
      const auto& quant_tensor = tensors.at(quant_inputs[0]);
      AssertQnnGraphTensor(quant_tensor, input_shape,
                           profile == NmsProfile::Uint8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16);
      const auto& quant = quant_tensor.at("quant_params");
      EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
      const auto& encoding = quant.contains("scale_offset") ? quant.at("scale_offset") : quant.at("bw_scale_offset");
      EXPECT_FLOAT_EQ(encoding.at("scale").get<float>(), i == 0 ? kNmsBoxesScale : kNmsScoresScale);
      EXPECT_EQ(encoding.at("offset"), 0);
      size_t producers = 0;
      for (const auto& node : nodes) {
        if (node.at("output_names") == nlohmann::json(quant_inputs)) {
          EXPECT_EQ(node.at("type"), QNN_OP_QUANTIZE);
          const auto source = node.at("input_names").get<std::vector<std::string>>();
          ASSERT_EQ(source.size(), 1u);
          AssertQnnGraphTensor(tensors.at(source[0]), input_shape,
                               QNN_DATATYPE_FLOAT_32);
          EXPECT_EQ(tensors.at(source[0]).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
          ++producers;
        }
      }
      EXPECT_EQ(producers, 1u);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime
