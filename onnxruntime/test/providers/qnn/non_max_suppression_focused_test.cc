// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/nonmaxsuppression_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <optional>
#include <type_traits>
#include <unordered_map>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#endif

namespace onnxruntime {
namespace test {

namespace {
inline const std::vector<NmsTranslationSpec> kNmsTranslationSpecs{
    {"NonMaxSuppression_Basic", {1, 6, 4}, {1, 1, 6}, 3, 0.5f, 0.0f},
    {"NonMaxSuppression_IouThresholdLow", {1, 4, 4}, {1, 1, 4}, 4, 0.3f, 0.0f},
    {"NonMaxSuppression_IouThresholdHigh", {1, 3, 4}, {1, 1, 3}, 3, 0.7f, 0.0f},
    {"NonMaxSuppression_ScoreThreshold", {1, 4, 4}, {1, 1, 4}, 4, 0.5f, 0.5f},
    {"NonMaxSuppression_MaxBoxesLimit", {1, 3, 4}, {1, 1, 3}, 1, 0.5f, 0.0f},
};

inline const std::vector<NmsRuntimeSpec> kNmsRuntimeSpecs{
    {"NonMaxSuppression_HTP_Float", NmsProfile::Float},
    {"NonMaxSuppression_HTP_QDQ_Uint8", NmsProfile::Uint8},
    {"NonMaxSuppression_HTP_QDQ_Uint16", NmsProfile::Uint16},
};

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
std::vector<NmsRuntimeSpec> GetNmsSessionSpecs() {
  std::vector<NmsRuntimeSpec> result;
  for (const auto& spec : kNmsRuntimeSpecs) {
    if (spec.profile != NmsProfile::Float) result.push_back(spec);
  }
  return result;
}

std::vector<NmsRuntimeSpec> GetNmsSnapshotSpecs() {
  std::vector<NmsRuntimeSpec> result;
  for (const auto& spec : kNmsRuntimeSpecs) {
    if (spec.profile == NmsProfile::Float) result.push_back(spec);
  }
  return result;
}
#endif
}  // namespace

// Accuracy: numerical execution and full graph fallback

namespace {

// Keep numerical scenario construction local. Literal feeds and initializer
// creation order match the legacy HTP models and the paired session snapshots.
GetTestModelFn BuildNmsAccuracyModel(NmsProfile profile) {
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

void RunNmsAccuracy(const NmsRuntimeSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  if (spec.profile == NmsProfile::Float) {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  } else if (spec.profile == NmsProfile::Uint8) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  }
  ModelTestBuilder helper;
  BuildNmsAccuracyModel(spec.profile)(helper);
  for (const auto& domain : std::vector<std::pair<std::string, int>>{{"", 11}, {kMSDomain, 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain.first);
    import->set_version(domain.second);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  ASSERT_TRUE(helper.model_.SerializeToString(&model_data));
  std::vector<Ort::Value> expected;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model_data, "NMS_CPU", helper.feeds_, expected));

  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_nms_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  } cleanup{directory};
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  bool graph_checked = false;
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps[0]);
    ASSERT_TRUE(stream.good());
    const auto graph = nlohmann::json::parse(stream);
    ASSERT_NO_FATAL_FAILURE(AssertNmsGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}, true, spec.profile));
    graph_checked = true;
  };
  std::vector<Ort::Value> actual;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model_data, "NMS_QNN", options, ExpectedEPNodeAssignment::All,
                                         helper.feeds_, actual, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                         {}, std::nullopt, &checker));
  ASSERT_TRUE(graph_checked);
  ASSERT_EQ(expected.size(), 1u);
  ASSERT_EQ(actual.size(), 1u);
  const auto exp_info = expected[0].GetTensorTypeAndShapeInfo();
  const auto act_info = actual[0].GetTensorTypeAndShapeInfo();
  EXPECT_EQ(exp_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  EXPECT_EQ(act_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  const auto exp_shape = exp_info.GetShape();
  const auto act_shape = act_info.GetShape();
  ASSERT_EQ(exp_shape.size(), 2u);
  ASSERT_EQ(act_shape.size(), 2u);
  ASSERT_EQ(exp_shape[1], int64_t{3});
  ASSERT_EQ(act_shape[1], int64_t{3});
  ASSERT_GE(act_shape[0], exp_shape[0]);
  EXPECT_EQ(act_shape, (std::vector<int64_t>{2, 3}));
  // Legacy oracle: compare exactly the first reference-row-count triples,
  // sorting each prefix independently. Padding values are not an oracle.
  using Row = std::array<int64_t, 3>;
  std::vector<Row> exp_rows, act_rows;
  const auto* exp_data = expected[0].GetTensorData<int64_t>();
  const auto* act_data = actual[0].GetTensorData<int64_t>();
  for (int64_t r = 0; r < exp_shape[0]; ++r) {
    exp_rows.push_back({exp_data[3 * r], exp_data[3 * r + 1], exp_data[3 * r + 2]});
    act_rows.push_back({act_data[3 * r], act_data[3 * r + 1], act_data[3 * r + 2]});
  }
  std::sort(exp_rows.begin(), exp_rows.end());
  std::sort(act_rows.begin(), act_rows.end());
  EXPECT_EQ(exp_rows, act_rows);
  EXPECT_EQ(exp_rows, (std::vector<Row>{{0, 0, 0}, {0, 0, 2}}));
}

}  // namespace

class QnnAcc_NonMaxSuppression_AccuracyTest
    : public QnnHTPBackendTests,
      public ::testing::WithParamInterface<NmsRuntimeSpec> {};

TEST_P(QnnAcc_NonMaxSuppression_AccuracyTest, Case) {
  RunNmsAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(, QnnAcc_NonMaxSuppression_AccuracyTest, ::testing::ValuesIn(kNmsRuntimeSpecs),
                         [](const ::testing::TestParamInfo<NmsRuntimeSpec>& i) { return std::string(i.param.name); });

// Component: translation and early rejection

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

void CheckNmsTranslation(const NmsTranslationSpec& spec, bool graph_output = true,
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
  ASSERT_NO_FATAL_FAILURE(AssertNmsGraph(wrapper->GetQnnJSONGraph(), spec, graph_output));
}

// These guards return before backend dispatch. A mock HTP fixture does not
// change their common classification; no numerical partner is required.
void CheckNmsRejection(const char* error, int64_t center = 0, int dynamic_slot = -1,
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
  CheckNmsTranslation(GetParam());
}

INSTANTIATE_TEST_SUITE_P(, QnnUnit_NonMaxSuppression_OpBuilderTest, ::testing::ValuesIn(kNmsTranslationSpecs),
                         [](const ::testing::TestParamInfo<NmsTranslationSpec>& i) { return std::string(i.param.name); });

TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_CenterPointBox) {
  CheckNmsRejection("center_point_box == 0", 1);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_DynamicMaxBoxes) {
  CheckNmsRejection("constant initializers", 0, 2);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_DynamicIouThreshold) {
  CheckNmsRejection("constant initializers", 0, 3);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_ZeroMaxBoxes) {
  CheckNmsRejection("must be > 0", 0, -1, 0);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, NonMaxSuppression_Fallback_AbsentMaxBoxes) {
  CheckNmsRejection("must be provided", 0, -1, 3, true);
}

// Enhancements: distinct optional-input, validation and internal-output contracts.
TEST(QnnUnit_NonMaxSuppression_ComponentTest, DynamicScoreThresholdIsRejected) {
  CheckNmsRejection("constant initializers", 0, 4);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InvalidBoxesRankIsRejected) {
  CheckNmsRejection("boxes must be rank 3", 0, -1, 3, false, {3, 4});
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InvalidBoxesLastDimensionIsRejected) {
  CheckNmsRejection("last dimension must be 4", 0, -1, 3, false, {1, 3, 5});
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InvalidScoresRankIsRejected) {
  CheckNmsRejection("scores must be rank 3", 0, -1, 3, false, {1, 3, 4}, {1, 3});
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, AbsentThresholdsEmitZeroDefaults) {
  CheckNmsTranslation({"Defaults", {1, 3, 4}, {1, 1, 3}, 3, 0.0f, 0.0f}, true, true);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, AbsentIouSlotPreservesScoreThreshold) {
  CheckNmsTranslation({"AbsentIou", {1, 3, 4}, {1, 1, 3}, 3, 0.0f, 0.5f}, true, false, true);
}
TEST(QnnUnit_NonMaxSuppression_ComponentTest, InternalOutputUsesNativeInt32WithoutCast) {
  CheckNmsTranslation({"Internal", {2, 4, 4}, {2, 3, 4}, 2, 0.5f, 0.0f}, false);
}

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

// Snapshot: direct Float NMS translation

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

void RunNmsSnapshot(const NmsRuntimeSpec& spec) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddScalarInt64("max_output_boxes", 2);
  g_mock_init_reg.AddScalarFloat("iou_threshold", 0.5f);
  g_mock_init_reg.AddScalarFloat("score_threshold", 0.0f);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"boxes", "scores"}, {"selected_indices"});
  ASSERT_NE(wrapper, nullptr);
  std::vector<OrtNodeUnitIODef> inputs{
      MakeMockIODef("boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 4, 4}),
      MakeMockIODef("scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1, 4}),
      MakeMockIODef("max_output_boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{}),
      MakeMockIODef("iou_threshold", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}),
      MakeMockIODef("score_threshold", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{})};
  auto output = MakeMockIODef("selected_indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2, 3});
  auto unit = MakeMockNodeUnit("NonMaxSuppression", inputs, {output}, "nms_node", "", 11, 0,
                               {FakeOpAttr::MakeInt64("center_point_box", 0)});
  const auto* builder = qnn::GetOpBuilder("NonMaxSuppression");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE(AssertNmsGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}));
  const auto& nodes = graph.at("graph").at("nodes");
  ASSERT_EQ(nodes.size(), 2u);
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_NON_MAX_SUPPRESSION) {
      EXPECT_EQ(node.at("input_names"), nlohmann::json::array({"boxes", "scores"}));
    }
  }
  const auto& tensors = graph.at("graph").at("tensors");
  for (const auto* name : {"boxes", "scores"}) {
    EXPECT_EQ(tensors.at(name).at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  }
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/non_max_suppression");
}

}  // namespace

class QnnSnapshot_NonMaxSuppression_OpBuilderTest : public ::testing::TestWithParam<NmsRuntimeSpec> {};
TEST_P(QnnSnapshot_NonMaxSuppression_OpBuilderTest, Case) { RunNmsSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_NonMaxSuppression_OpBuilderTest, ::testing::ValuesIn(GetNmsSnapshotSpecs()),
    [](const ::testing::TestParamInfo<NmsRuntimeSpec>& info) { return std::string(info.param.name); });

#endif  // non-minimal internal-symbol build

// Session Snapshot: separate input Q/DQ composition

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

class QnnSnapshot_NonMaxSuppression_SessionTest
    : public QnnHTPBackendTests,
      public ::testing::WithParamInterface<NmsRuntimeSpec> {};

TEST_P(QnnSnapshot_NonMaxSuppression_SessionTest, Case) {
  const auto& spec = GetParam();
  const ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Graph-only checks deliberately do not inherit ARM64 inference-only skips.
  // Existing session goldens keep their original keys; paired runtime IDs use legacy stems.
  const auto* golden_name = spec.profile == NmsProfile::Uint8 ? "QDQ_Uint8" : "QDQ_Uint16";
  AssertSessionSnapshotJson(BuildNmsAccuracyModel(spec.profile), options, 11, golden_name,
                            "session_snapshot/builder/opbuilder/non_max_suppression",
                            [&](const nlohmann::json& graph) {
                              AssertNmsGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}, true, spec.profile);
                            });
}

INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_NonMaxSuppression_SessionTest, ::testing::ValuesIn(GetNmsSessionSpecs()),
                         [](const ::testing::TestParamInfo<NmsRuntimeSpec>& i) { return std::string(i.param.name); });

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

}  // namespace test
}  // namespace onnxruntime
