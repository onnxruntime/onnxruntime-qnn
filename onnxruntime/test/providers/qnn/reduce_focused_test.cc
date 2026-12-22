// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <cstring>
#include <type_traits>
#include <unordered_map>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#endif

namespace onnxruntime {
namespace test {

namespace {
inline const std::vector<ReduceSpec> kReduceMaxComponentSpecs{
    {"ReduceMaxOpset18", "ReduceMax", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxOpset13", "ReduceMax", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
};

inline const std::vector<ReduceSpec> kReduceMaxHtpSpecs{
    {"ReduceMaxU8Opset18", "ReduceMax", ReduceProfile::U8, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxU8Opset13", "ReduceMax", ReduceProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxS8Opset18", "ReduceMax", ReduceProfile::S8, 18, {3, 3}, {1, 1}, {0, 1}, true, ReduceInputKind::EvenlySpaced},
};

inline const std::vector<ReduceSpec> kReduceProdComponentSpecs{
    {"ReduceProdOpset18_SlightlyInaccurate_WindowsLinuxX64", "ReduceProd", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceProdOpset18", "ReduceProd", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, -8.2f, 0.0f, 10.0f}},
    {"ReduceProdOpset13", "ReduceProd", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, -8.2f, 0.0f, 10.0f}},
};

inline const std::vector<ReduceSpec> kReduceSumComponentSpecs{
    {"ReduceSumOpset13_Int32", "ReduceSum", ReduceProfile::Int32, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset11_Int32", "ReduceSum", ReduceProfile::Int32, 11, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset13_Float", "ReduceSum", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset11_Float", "ReduceSum", ReduceProfile::Float, 11, {2, 2}, {1, 1}, {0, 1}, true},
};

inline const std::vector<ReduceSpec> kReduceSumHtpSpecs{
    // Preserve legacy provenance: the case name says Opset11, but its effective opset is 13.
    {"ReduceSumOpset11_5D_FP32_as_FP16", "ReduceSum", ReduceProfile::Fp32AsFp16, 13, {1, 12, 249, 2, 4}, {1, 12, 249, 2}, {-1}, false},
    {"ReduceSumU8Opset13", "ReduceSum", ReduceProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true},
    {"ReduceSumU8Opset13_LastAxis", "ReduceSum", ReduceProfile::U8, 13, {2, 2}, {2, 1}, {1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceSumU8Opset11", "ReduceSum", ReduceProfile::U8, 11, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true},
    {"ReduceSumS8Opset13", "ReduceSum", ReduceProfile::S8, 13, {3, 3}, {1, 1}, {0, 1}, true, ReduceInputKind::EvenlySpaced, -10.0f, 20.0f},
    {"ReduceSumS8Opset13_NoKeepDims", "ReduceSum", ReduceProfile::S8, 13, {3, 3}, {3}, {1}, false, ReduceInputKind::EvenlySpaced},
    {"ReduceSumS8Opset13_Rank5", "ReduceSum", ReduceProfile::S8, 13, {1, 3, 4, 4, 2}, {1, 1, 1, 1, 1}, {0, 1, 2, 3, 4}, true, ReduceInputKind::EvenlySpaced},
    {"ReduceSumU8Opset13_Rank5_LastAxis", "ReduceSum", ReduceProfile::U8, 13, {2, 12, 124, 2, 4}, {2, 12, 124, 2}, {-1}, false, ReduceInputKind::EvenlySpaced, -100.0f, 100.0f},
};

inline const ReduceSpec kReduceSumRank6Spec{
    "ReduceSumS8Opset13_Rank6_Unsupported", "ReduceSum", ReduceProfile::S8, 13, {1, 3, 4, 4, 2, 1}, {1, 3, 4, 4, 2}, {-1}, false, ReduceInputKind::EvenlySpaced, -10.0f, 10.0f, {}, false, true};

// Enhancement: two reductions of the same input share a single axes initializer.
inline const std::vector<ReduceSpec> kReduceSumEnhancementSpecs{
    {"ReduceSumU8Opset13_SharedAxes", "ReduceSum", ReduceProfile::U8, 13, {2, 2}, {2, 1}, {1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}, false, false, true},
};

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
std::vector<ReduceSpec> GetReduceMaxSessionSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (std::string(spec.name) == "ReduceMaxU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSpec> GetReduceMaxSnapshotSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (std::string(spec.name) != "ReduceMaxU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSpec> GetReduceSumSessionSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (std::string(spec.name) == "ReduceSumU8Opset13") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSpec> GetReduceSumSnapshotSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (std::string(spec.name) != "ReduceSumU8Opset13") result.push_back(spec);
  }
  return result;
}
#endif
}  // namespace

// Accuracy: numerical execution and full graph fallback

namespace {

// The source-local model constructors are shared by Accuracy and retained sessions.
GetTestModelFn BuildReduceFp32Model(const ReduceSpec& spec) {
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
GetTestQDQModelFn<QType> BuildReduceQDQModel(const ReduceSpec& spec) {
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

// Local graph-dump staging follows the maintained Accuracy graph-checker pattern.
// Helper-default skips run before staging; callers keep their original execution helpers.
struct ReduceAccuracyDump {
  std::filesystem::path directory;
  ReduceAccuracyDump() {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    directory = std::filesystem::temp_directory_path() /
                ("qnn_reduce_accuracy_" + std::string(info->test_suite_name()) + "." + info->name());
    std::filesystem::create_directories(directory);
  }
  ~ReduceAccuracyDump() {
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  }
  void AssertReduceGraph(const std::function<void(const nlohmann::json&)>& assertion) const {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    ASSERT_NO_FATAL_FAILURE(assertion(graph));
  }
};

template <typename QType>
void RunReduceQDQAccuracy(const ReduceSpec& spec) {
  auto options = MakeReduceHtpProviderOptions(spec);
  // Match the default skip_v68_qdq=true before creating any temporary files.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto assignment = ExpectedEPNodeAssignment::All;
  const auto tolerance = spec.tie_rounding_tolerance ? GetV79OrLaterTieRoundingTolerance(8) : QDQTolerance();
  ReduceAccuracyDump dump;
  options["json_qnn_graph_dir"] = dump.directory.string();
  std::vector<QuantParams<QType>> output_params;
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceInput(spec));
  const auto build = BuildReduceQDQModel<QType>(spec);
  auto checked_build = [&](ModelTestBuilder& model, std::vector<QuantParams<QType>>& params) {
    output_params = params;  // Actual CPU-derived params supplied by the maintained helper.
    build(model, params);
  };
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertReduceGraph([&](const nlohmann::json& graph) { AssertReduceQDQGraph(graph, spec, input_params, output_params); });
  };
  TestQDQModelAccuracy<QType>(BuildReduceFp32Model(spec), checked_build, options, spec.opset, assignment, tolerance,
                              OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

void RunReduceAccuracy(const ReduceSpec& spec) {
  if (spec.profile == ReduceProfile::Fp32AsFp16) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    auto options = MakeReduceHtpProviderOptions(spec);
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
    ReduceAccuracyDump dump;
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = dump.directory.string();
    std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
      dump.AssertReduceGraph([&](const nlohmann::json& graph) { AssertReduceGraph(graph, spec, 0x0232u); });
    };
    RunQnnModelTest(BuildReduceFp32Model(spec), options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.03f), &checker});
  } else if (spec.profile == ReduceProfile::S8) {
    RunReduceQDQAccuracy<int8_t>(spec);
  } else {
    RunReduceQDQAccuracy<uint8_t>(spec);
  }
}

}  // namespace

class QnnAcc_ReduceMax_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnAcc_ReduceMax_AccuracyTest, Case) { RunReduceAccuracy(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMax_AccuracyTest, ::testing::ValuesIn(kReduceMaxHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceSum_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnAcc_ReduceSum_AccuracyTest, Case) { RunReduceAccuracy(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceSum_AccuracyTest, ::testing::ValuesIn(kReduceSumHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceSumEnhancement_AccuracyTest : public QnnHTPBackendTests,
                                                 public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnAcc_ReduceSumEnhancement_AccuracyTest, Case) { RunReduceAccuracy(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceSumEnhancement_AccuracyTest, ::testing::ValuesIn(kReduceSumEnhancementSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

// Component: local translation and rejection

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

const QNN_INTERFACE_VER_TYPE* reduce_validator = nullptr;
size_t reduce_validation_calls = 0;
Qnn_ErrorHandle_t reduce_validation_result = QNN_SUCCESS;

void SetupReduceAxesInitializer(const std::vector<int64_t>& axes) {
  MockInitSpec init;
  init.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  init.dims = {static_cast<int64_t>(axes.size())};
  init.raw_bytes.resize(axes.size() * sizeof(int64_t));
  if (!axes.empty()) std::memcpy(init.raw_bytes.data(), axes.data(), init.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(init));
}

std::vector<FakeOpAttr> MakeReduceMockAttributes(const ReduceSpec& spec) {
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims)};
  if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  return attrs;
}

void RunReduceTranslation(const ReduceSpec& spec) {
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput(spec.op_type, spec.opset);
  if (axes_input) SetupReduceAxesInitializer(spec.axes);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"input"};
  ctx.input_info.indices = {{"input", 0}};
  ctx.output_info.names = {"output"};
  ctx.output_info.indices = {{"output", 0}};
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_TENSOR_NO_ERROR;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_GRAPH_NO_ERROR;
  };
  // Common declared-shape/axes/dtype translation, without CPU-backend inference or validation.
  // Explicit CPU metadata allows INT32 and ReduceProd to reach that common builder boundary.
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::CPU);
  int context_token{};
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce"));
  const auto dtype = spec.profile == ReduceProfile::Int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockIODef("input", dtype, spec.input_shape)};
  if (axes_input) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
  }
  auto output = MakeMockIODef("output", dtype, spec.output_shape);
  auto node = MakeMockNodeUnit(spec.op_type, inputs, {output}, "reduce", "", spec.opset, 0, MakeReduceMockAttributes(spec));
  const auto* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertReduceGraph(wrapper->GetQnnJSONGraph(), spec,
                                            spec.profile == ReduceProfile::Int32 ? 0x0032u : 0x0232u));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));  // initializer becomes a parameter, not a data edge
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

void AssertReduceAxesRejection(const char* op, bool empty_noop) {
  const int opset = std::string(op) == "ReduceSum" ? 13 : 18;
  g_mock_init_reg.clear();
  if (empty_noop) SetupReduceAxesInitializer({});
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::CPU);
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            std::vector<int64_t>{empty_noop ? 0 : 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto node = MakeMockNodeUnit(op, {input, axes}, {output}, "reduce", "", opset, 0,
                               {FakeOpAttr::MakeInt64("noop_with_empty_axes", empty_noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder(op);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(empty_noop ? "does not support NoOp" : "must be an initializer"),
            std::string::npos)
      << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

class QnnUnit_ReduceMax_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnUnit_ReduceMax_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceMax_OpBuilderTest, ::testing::ValuesIn(kReduceMaxComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnUnit_ReduceProd_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnUnit_ReduceProd_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceProd_OpBuilderTest, ::testing::ValuesIn(kReduceProdComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnUnit_ReduceSum_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnUnit_ReduceSum_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceSum_OpBuilderTest, ::testing::ValuesIn(kReduceSumComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

// Enhancements: common early rejections, before QNN backend validation.
TEST(QnnUnit_ReduceMax_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceMax", false); }
TEST(QnnUnit_ReduceProd_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceProd", false); }
TEST(QnnUnit_ReduceSum_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceSum", false); }
TEST(QnnUnit_ReduceMax_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceMax", true); }
TEST(QnnUnit_ReduceProd_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceProd", true); }
TEST(QnnUnit_ReduceSum_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceSum", true); }

TEST(QnnUnit_ReduceMax_ValidationTest, NegativeUnsortedAxesNormalizeToUint32) {
  RunReduceTranslation({"NegativeUnsortedAxes", "ReduceMax", ReduceProfile::Float, 18, {2, 3, 4}, {1, 3, 1}, {-1, 0}, true});
}

TEST(QnnUnit_ReduceSum_ValidationTest, EmptyAxesDefaultToAllDimensions) {
  RunReduceTranslation({"EmptyAxesDefault", "ReduceSum", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {}, true});
}

TEST(QnnUnit_ReduceProd_ValidationTest, HtpRejectedBeforeTranslation) {
  for (int opset : {13, 18}) {
    SCOPED_TRACE(opset);
    OpBuilderTestContext ctx;
    auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
    auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
    auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1});
    auto node = MakeMockNodeUnit("ReduceProd", {input}, {output}, "reduce", "", opset);
    const auto* builder = qnn::GetOpBuilder("ReduceProd");
    ASSERT_NE(builder, nullptr);
    const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(std::string(status.GetErrorMessage()).find("not supported by HTP backend"), std::string::npos);
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("input"));
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
  }
}

// Parity: the real HTP validator, not a stub returning an invented rank error.
TEST(QnnUnit_ReduceSum_ValidationTest, Rank6RejectedByHtpValidator) {
  QnnRealHtpBackendContext backend;
  if (!backend.IsValid()) GTEST_SKIP() << "HTP backend unavailable";
  const auto& spec = kReduceSumRank6Spec;
  g_mock_init_reg.clear();
  SetupReduceAxesInitializer(spec.axes);
  const auto params = GetTestInputQuantParams<int8_t>(MakeReduceInput(spec));
  const auto* scale = g_mock_init_reg.AddScalarFloat("scale", params.scale);
  const auto* zp = g_mock_init_reg.AddScalarInt8("zp", params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.qnn_validator_interface = backend.qnn_interface;
  ctx.validator_backend_handle = backend.backend_handle;
  reduce_validator = &backend.qnn_interface;
  reduce_validation_calls = 0;
  ctx.qnn_validator_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle,
                                                           Qnn_OpConfig_t config) -> Qnn_ErrorHandle_t {
    ++reduce_validation_calls;
    reduce_validation_result = reduce_validator->backendValidateOpConfig(handle, config);
    return reduce_validation_result;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, spec.input_shape, scale, zp);
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{1});
  auto output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, spec.output_shape, scale, zp);
  auto node = MakeMockQDQNodeUnit("ReduceSum", {input, axes}, {output}, "reduce", "", 13, 0, MakeReduceMockAttributes(spec));
  const auto* builder = qnn::GetOpBuilder("ReduceSum");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_GT(reduce_validation_calls, 0u);
  EXPECT_NE(reduce_validation_result, QNN_SUCCESS);
  EXPECT_NE(std::string(status.GetErrorMessage()).find("Failed to add node"), std::string::npos)
      << status.GetErrorMessage();
}

#endif  // non-minimal internal symbols

// Snapshot: single builder translation

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

// CPU reference/calibration finishes before the mock OrtApi is installed.
template <typename QType>
void CalibrateReduceSnapshot(const GetTestModelFn& build, int opset,
                             QuantParams<QType>& params, std::vector<float>* input_values = nullptr) {
  ModelTestBuilder reference;
  build(reference);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset}, {kMSDomain, 1}}) {
    auto* entry = reference.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  reference.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string serialized;
  ASSERT_TRUE(reference.model_.SerializeToString(&serialized));
  std::vector<Ort::Value> outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(serialized, "reduce_snapshot_reference", reference.feeds_, outputs));
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  if (input_values) {
    const auto& feed = reference.feeds_.at("input");
    const auto* data = feed.GetTensorData<float>();
    input_values->assign(data, data + feed.GetTensorTypeAndShapeInfo().GetElementCount());
  }
}

template <typename QType>
const OrtValueInfo* RegisterReduceZeroPoint(const char* name, QType value) {
  if constexpr (std::is_same_v<QType, int8_t>)
    return g_mock_init_reg.AddScalarInt8(name, value);
  else
    return g_mock_init_reg.AddScalarUint8(name, value);
}

template <typename QType>
void RunReduceQDQSnapshot(const ReduceSpec& spec) {
  QuantParams<QType> output_params;
  ASSERT_NO_FATAL_FAILURE(CalibrateReduceSnapshot<QType>(BuildReduceFp32Model(spec), spec.opset, output_params));
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceInput(spec));
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput(spec.op_type, spec.opset);
  if (axes_input) SetupReduceAxesInitializer(spec.axes);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
  const auto* input_zp = RegisterReduceZeroPoint("input_zp", input_params.zero_point);
  const auto* output_zp = RegisterReduceZeroPoint("output_zp", output_params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QType, int8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", dtype, spec.input_shape, input_scale, input_zp)};
  if (axes_input) inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                 std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, output_scale, output_zp);
  auto unit = MakeMockQDQNodeUnit(spec.op_type, inputs, {output}, "reduce", "", spec.opset, 0, MakeReduceMockAttributes(spec));
  const auto* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  constexpr uint32_t qnn_dtype = std::is_same_v<QType, int8_t> ? 0x0308u : 0x0408u;
  ASSERT_NO_FATAL_FAILURE(AssertReduceGraph(graph, spec, qnn_dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  ASSERT_NO_FATAL_FAILURE(AssertReduceQuantization(tensors.at("input"), input_params));
  ASSERT_NO_FATAL_FAILURE(AssertReduceQuantization(tensors.at("output"), output_params));
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reduce");
}

void RunReduceSnapshot(const ReduceSpec& spec) {
  if (spec.profile == ReduceProfile::Fp32AsFp16) {
    // FP16 precision is a backend execution option. Translation preserves FP32
    // graph IO; Accuracy continues to verify the actual FP16 execution path.
    g_mock_init_reg.clear();
    SetupReduceAxesInitializer(spec.axes);
    OpBuilderTestContext ctx;
    SetupMockInitRegistryStubs(ctx);
    QnnRealHtpBackendManagerContext htp;
    if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
    auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
    ASSERT_NE(wrapper, nullptr);
    auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_shape);
    auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                              std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())});
    auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
    auto unit = MakeMockNodeUnit(spec.op_type, {input, axes}, {output}, "reduce", "", spec.opset, 0, MakeReduceMockAttributes(spec));
    const auto* builder = qnn::GetOpBuilder(spec.op_type);
    ASSERT_NE(builder, nullptr);
    const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
    ASSERT_NO_FATAL_FAILURE(AssertReduceGraph(wrapper->GetQnnJSONGraph(), spec, QNN_DATATYPE_FLOAT_32));
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
    if (::testing::Test::HasFailure()) return;
    AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reduce");
  } else if (spec.profile == ReduceProfile::S8) {
    RunReduceQDQSnapshot<int8_t>(spec);
  } else {
    RunReduceQDQSnapshot<uint8_t>(spec);
  }
}

}  // namespace

class QnnSnapshot_ReduceMax_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceMax_OpBuilderTest, Case) { RunReduceSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_OpBuilderTest, ::testing::ValuesIn(GetReduceMaxSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSum_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSum_OpBuilderTest, Case) { RunReduceSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_OpBuilderTest, ::testing::ValuesIn(GetReduceSumSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

#endif  // non-minimal internal-symbol build

// Session Snapshot: QDQ selection and shared axes composition

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

template <typename QType>
void RunReduceQDQSessionSnapshot(const ReduceSpec& spec) {
  auto options = MakeReduceHtpProviderOptions(spec);
  // Preserve the legacy/Accuracy default before CPU reference or session preparation.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  std::vector<QuantParams<QType>> output_params;
  const auto build_float = BuildReduceFp32Model(spec);
  const auto build_qdq = BuildReduceQDQModel<QType>(spec);
  auto build = [&](ModelTestBuilder& model) {
    // Same maintained CPU reference and output calibration as TestQDQModelAccuracy.
    ModelTestBuilder reference;
    build_float(reference);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}}) {
      auto* opset = reference.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    reference.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string serialized;
    ASSERT_TRUE(reference.model_.SerializeToString(&serialized));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(serialized, "reduce_session_float_reference", reference.feeds_, outputs);
    ASSERT_EQ(outputs.size(), spec.shared_axes ? 2u : 1u);
    for (const auto& output : outputs) {
      const auto info = output.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      output_params.push_back(GetDataQuantParams<QType>(
          gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
    }
    build_qdq(model, output_params);
  };
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceInput(spec));
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "session_snapshot/builder/opbuilder/reduce",
                            [&](const nlohmann::json& graph) {
                              AssertReduceQDQGraph(graph, spec, input_params, output_params);
                            });
}

}  // namespace

class QnnSnapshot_ReduceMax_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceMax_SessionTest, Case) { RunReduceQDQSessionSnapshot<uint8_t>(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_SessionTest, ::testing::ValuesIn(GetReduceMaxSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSum_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSum_SessionTest, Case) { RunReduceQDQSessionSnapshot<uint8_t>(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_SessionTest, ::testing::ValuesIn(GetReduceSumSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSumEnhancement_SessionTest : public QnnHTPBackendTests,
                                                     public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSumEnhancement_SessionTest, Case) { RunReduceQDQSessionSnapshot<uint8_t>(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSumEnhancement_SessionTest, ::testing::ValuesIn(kReduceSumEnhancementSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

#endif  // non-minimal focused tier build

// Integration: rank-6 fallback

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_M_ARM64) || defined(_M_ARM64EC))

class QnnInteg_ReduceSum_PartitionTest : public QnnHTPBackendTests {};

// No QNN graph is generated for rank6. Component owns the real HTP validator
// rejection; this public session contract verifies the resulting CPU assignment.
TEST_F(QnnInteg_ReduceSum_PartitionTest, ReduceSumS8Opset13_Rank6_Unsupported) {
  const auto& spec = kReduceSumRank6Spec;
  GetTestModelFn build_float = [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceInput(spec));
    model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    model.MakeOutput("output");
    model.AddNode("reduce", spec.op_type, {"input", "axes"}, {"output"}, "", MakeReduceAttributes(spec));
  };
  GetTestQDQModelFn<int8_t> build_qdq = [spec](ModelTestBuilder& model,
                                               std::vector<QuantParams<int8_t>>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    const auto input = MakeReduceInput(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<int8_t>(input);
    const auto qdq_input = AddQDQNodePair<int8_t>(model, "qdq_in", "input", params.scale, params.zero_point);
    model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    model.AddNode("reduce", spec.op_type, {qdq_input, "axes"}, {"reduce_out"}, "", MakeReduceAttributes(spec));
    AddQDQNodePairWithOutputAsGraphOutput<int8_t>(model, "qdq_out", "reduce_out",
                                                  output_params[0].scale, output_params[0].zero_point);
  };
  // Preserve legacy's default V68 QDQ skip and None assignment check. The
  // maintained helper deliberately makes no numerical claim for None.
  TestQDQModelAccuracy<int8_t>(build_float, build_qdq, MakeReduceHtpProviderOptions(spec), spec.opset,
                               ExpectedEPNodeAssignment::None, QDQTolerance());
}

#endif  // non-minimal executing HTP platforms

}  // namespace test
}  // namespace onnxruntime
