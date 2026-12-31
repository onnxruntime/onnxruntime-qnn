// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/non_max_suppression_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/non_max_suppression_utils.h"

namespace onnxruntime {
namespace test {

namespace {

void AssertNonMaxSuppressionTranslation(const NmsTranslationSpec& spec, bool graph_output = true,
                                        bool omit_thresholds = false, bool omit_iou = false) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddScalarInt64("max_boxes", spec.max_boxes);
  if (!omit_thresholds && !omit_iou) g_mock_init_reg.AddScalarFloat("iou", spec.iou);
  if (!omit_thresholds) g_mock_init_reg.AddScalarFloat("score", spec.score);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"boxes", "scores"};
  ctx.input_info.indices = {{"boxes", 0}, {"scores", 1}};
  if (graph_output) {
    ctx.output_info.names = {"indices"};
    ctx.output_info.indices = {{"indices", 0}};
  }
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&token), "nms"));
  std::vector<OrtNodeUnitIODef> inputs{
      MakeMockIODef("boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.boxes_shape),
      MakeMockIODef("scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.scores_shape),
      MakeMockIODef("max_boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{})};
  if (!omit_thresholds) {
    inputs.push_back(omit_iou ? MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, std::nullopt)
                              : MakeMockIODef("iou", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}));
    inputs.push_back(MakeMockIODef("score", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}));
  }
  auto output = MakeMockIODef("indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                              std::vector<int64_t>{spec.boxes_shape[0] * spec.scores_shape[1] * spec.max_boxes, 3});
  auto node = MakeMockNodeUnit("NonMaxSuppression", inputs, {output}, "nms", "", 11, 0,
                               {FakeOpAttr::MakeInt64("center_point_box", 0)});
  const auto* builder = qnn::GetOpBuilder("NonMaxSuppression");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertNonMaxSuppressionGraph(wrapper->GetQnnJSONGraph(), spec, graph_output));
}

// These guards return before backend dispatch. A mock HTP fixture does not
// change their common classification; no numerical partner is required.
void AssertNonMaxSuppressionRejection(const char* error, int64_t center = 0, int dynamic_slot = -1,
                                      int64_t max_boxes = 3, bool absent_max = false,
                                      std::vector<int64_t> boxes_shape = {1, 3, 4},
                                      std::vector<int64_t> scores_shape = {1, 1, 3}) {
  g_mock_init_reg.clear();
  if (!absent_max && dynamic_slot != 2) g_mock_init_reg.AddScalarInt64("max_boxes", max_boxes);
  if (dynamic_slot != 3) g_mock_init_reg.AddScalarFloat("iou", 0.5f);
  if (dynamic_slot != 4) g_mock_init_reg.AddScalarFloat("score", 0.0f);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  // Any backend call would be beyond the guard claimed by these tests.
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ADD_FAILURE() << "Rejection must occur before backend validation";
    return QNN_SUCCESS;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  std::vector<OrtNodeUnitIODef> inputs{
      MakeMockIODef("boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, boxes_shape),
      MakeMockIODef("scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, scores_shape)};
  if (!absent_max) {
    inputs.push_back(MakeMockIODef("max_boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{}));
    inputs.push_back(MakeMockIODef("iou", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}));
    inputs.push_back(MakeMockIODef("score", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}));
  }
  auto output = MakeMockIODef("indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{3, 3});
  auto node = MakeMockNodeUnit("NonMaxSuppression", inputs, {output}, "nms", "", 11, 0,
                               {FakeOpAttr::MakeInt64("center_point_box", center)});
  const auto* builder = qnn::GetOpBuilder("NonMaxSuppression");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(error), std::string::npos) << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("indices"));
}

}  // namespace

class QnnUnit_NonMaxSuppression_OpBuilderTest : public ::testing::TestWithParam<NmsTranslationSpec> {};

TEST_P(QnnUnit_NonMaxSuppression_OpBuilderTest, EmitsScalarParamsPaddedIndicesAndCast) {
  AssertNonMaxSuppressionTranslation(GetParam());
}

INSTANTIATE_TEST_SUITE_P(, QnnUnit_NonMaxSuppression_OpBuilderTest, ::testing::ValuesIn(kNmsTranslationSpecs),
                         [](const ::testing::TestParamInfo<NmsTranslationSpec>& i) { return std::string(i.param.name); });

TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_CenterPointBox) {
  AssertNonMaxSuppressionRejection("center_point_box == 0", 1);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_DynamicMaxBoxes) {
  AssertNonMaxSuppressionRejection("constant initializers", 0, 2);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_DynamicIouThreshold) {
  AssertNonMaxSuppressionRejection("constant initializers", 0, 3);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_ZeroMaxBoxes) {
  AssertNonMaxSuppressionRejection("must be > 0", 0, -1, 0);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_AbsentMaxBoxes) {
  AssertNonMaxSuppressionRejection("must be provided", 0, -1, 3, true);
}

// Enhancements: distinct optional-input, validation and internal-output contracts.
TEST(QnnUnit_NonMaxSuppression_ComponentTest, DynamicScoreThresholdIsRejected) {
  AssertNonMaxSuppressionRejection("constant initializers", 0, 4);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InvalidBoxesRankIsRejected) {
  AssertNonMaxSuppressionRejection("boxes must be rank 3", 0, -1, 3, false, {3, 4});
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InvalidBoxesLastDimensionIsRejected) {
  AssertNonMaxSuppressionRejection("last dimension must be 4", 0, -1, 3, false, {1, 3, 5});
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InvalidScoresRankIsRejected) {
  AssertNonMaxSuppressionRejection("scores must be rank 3", 0, -1, 3, false, {1, 3, 4}, {1, 3});
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, AbsentThresholdsEmitZeroDefaults) {
  AssertNonMaxSuppressionTranslation({"Defaults", {1, 3, 4}, {1, 1, 3}, 3, 0.0f, 0.0f}, true, true);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, AbsentIouSlotPreservesScoreThreshold) {
  AssertNonMaxSuppressionTranslation({"AbsentIou", {1, 3, 4}, {1, 1, 3}, 3, 0.0f, 0.5f}, true, false, true);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InternalOutputUsesNativeInt32WithoutCast) {
  AssertNonMaxSuppressionTranslation({"Internal", {2, 4, 4}, {2, 3, 4}, 2, 0.5f, 0.0f}, false);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
