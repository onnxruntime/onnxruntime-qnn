// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#endif

namespace onnxruntime {
namespace test {

namespace {
inline const std::vector<ReduceMinSpec> kReduceMinComponentSpecs = {
    {"ReduceMinOpset18", ReduceMinProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}},
    {"ReduceMinOpset13", ReduceMinProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}},
};

inline const std::vector<ReduceMinSpec> kReduceMinHtpSpecs = {
    {"ReduceMinU8Opset18", ReduceMinProfile::QdqU8, 18, {2, 2}, {1, 1}, {0, 1}},
    {"ReduceMinU8Opset13", ReduceMinProfile::QdqU8, 13, {2, 2}, {1, 1}, {0, 1}},
    // Exact GetFloatDataInRange(-10, 10, 9) legacy input, including draw-free setup.
    {"ReduceMinS8Opset18", ReduceMinProfile::QdqS8, 18, {3, 3}, {1, 1}, {0, 1}, true, {-10.0f, -7.5f, -5.0f, -2.5f, 0.0f, 2.5f, 5.0f, 7.5f, 10.0f}},
};
// The first four entries preserve the four HTP legacy ReduceMean scenarios.
// Keep literal data and GetFloatDataInRange's iterative rounding unchanged.
inline const std::vector<ReduceMeanSpec> kReduceMeanSpecs = {
    {"ReduceMeanU8Opset18", 18, {2, 2}, {0, 1}, {1, 1}, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true, false, true},
    {"ReduceMeanU8Opset18_LastAxis", 18, {2, 2}, {1}, {2, 1}, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceMeanU8Opset13", 13, {2, 2}, {0, 1}, {1, 1}, {-10.0f, 3.21289f, -5.9981f, 10.0f}, true, false, true},
    {"ReduceMeanS8Opset18", 18, {1, 3, 4, 4}, {0, 1, 2, 3}, {1, 1, 1, 1}, GetFloatDataInRange(-10.0f, 20.0f, 48), true, true},
    {"NegativeAxis", 18, {2, 2}, {-1}, {2, 1}, {2.0f, 4.0f, 6.0f, 8.0f}},
    {"NoKeepDims", 18, {2, 2}, {1}, {2}, {2.0f, 4.0f, 6.0f, 8.0f}, false},
};

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
std::vector<ReduceMinSpec> GetReduceMinSessionSpecs() {
  std::vector<ReduceMinSpec> result;
  for (const auto& spec : kReduceMinHtpSpecs) {
    if (std::string(spec.name) == "ReduceMinU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceMinSpec> GetReduceMinSnapshotSpecs() {
  std::vector<ReduceMinSpec> result;
  for (const auto& spec : kReduceMinHtpSpecs) {
    if (std::string(spec.name) != "ReduceMinU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceMeanSpec> GetReduceMeanSessionSpecs() {
  std::vector<ReduceMeanSpec> result;
  for (const auto& spec : kReduceMeanSpecs) {
    if (std::string(spec.name) == "ReduceMeanU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceMeanSpec> GetReduceMeanSnapshotSpecs() {
  std::vector<ReduceMeanSpec> result;
  for (const auto& spec : kReduceMeanSpecs) {
    if (std::string(spec.name) != "ReduceMeanU8Opset18") result.push_back(spec);
  }
  return result;
}
#endif
}  // namespace

// Accuracy: unchanged numerical and session graph checks

namespace {

template <typename QType>
void RunReduceMeanQDQAccuracy(const ReduceMeanSpec& spec) {
  auto options = MakeReduceMeanProviderOptions();
  // Match the helper's default gate, including its compile-time platform condition.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_reducemean_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  } cleanup{directory};
  options["json_qnn_graph_dir"] = directory.string();
  std::vector<QuantParams<QType>> observed_output_params;
  auto float_model = [&spec](ModelTestBuilder& builder) { BuildReduceMeanFp32Model(builder, spec); };
  auto qdq_model = [&spec, &observed_output_params](ModelTestBuilder& builder,
                                                    std::vector<QuantParams<QType>>& output_params) {
    observed_output_params = output_params;
    BuildReduceMeanQDQModel<QType>(builder, spec, output_params);
  };
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    // TestQDQModelAccuracy honors the optional framework dump directory.
    // Keep its normal diagnostic mode usable without weakening graph checks.
    const auto dump_directory = QNNTestEnvironment::GetInstance().dump_json()
                                    ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                                    : directory;
    for (const auto& entry : std::filesystem::directory_iterator(dump_directory)) {
      if (entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log") == std::string::npos) dumps.push_back(entry.path());
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    AssertReduceMeanSessionGraph<QType>(graph, spec, observed_output_params);
  };
  const auto tolerance = spec.tie_rounding_tolerance ? GetV79OrLaterTieRoundingTolerance(8) : QDQTolerance{};
  TestQDQModelAccuracy<QType>(float_model, qdq_model, options, spec.opset, ExpectedEPNodeAssignment::All,
                              tolerance, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}

}  // namespace

class QnnAcc_ReduceMean_AccuracyTest : public QnnHTPBackendTests,
                                       public ::testing::WithParamInterface<ReduceMeanSpec> {};
TEST_P(QnnAcc_ReduceMean_AccuracyTest, Case) {
  if (GetParam().signed_qdq)
    RunReduceMeanQDQAccuracy<int8_t>(GetParam());
  else
    RunReduceMeanQDQAccuracy<uint8_t>(GetParam());
}
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMean_AccuracyTest, ::testing::ValuesIn(kReduceMeanSpecs),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

namespace {

template <typename QType>
void RunReduceMinQDQAccuracy(const ReduceMinSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Preserve TestQDQModelAccuracy's default gate before allocating dump files.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_reducemin_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  } cleanup{directory};
  options["json_qnn_graph_dir"] = directory.string();

  const auto input = MakeReduceMinInput<TestInputDef<float>>(spec);
  const auto input_params = GetTestInputQuantParams<QType>(input);
  QuantParams<QType> output_params;
  std::vector<float> float_input;
  auto build_float = BuildReduceMinFp32Model(spec, input);
  GetTestModelFn float_model = [&](ModelTestBuilder& builder) {
    build_float(builder);
    const auto& feed = builder.feeds_.at("input");
    const auto* values = feed.GetTensorData<float>();
    float_input.assign(values, values + feed.GetTensorTypeAndShapeInfo().GetElementCount());
  };
  auto build_qdq = BuildReduceMinQDQModel(spec, input, input_params);
  GetTestQDQModelFn<QType> qdq_model = [&](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    ASSERT_EQ(params.size(), 1u);
    output_params = params[0];
    build_qdq(builder, params);
    // Compare every draw, not just ranges: both builders start with the fixed
    // ModelTestBuilder seed (2345), before any axes/QDQ initializers.
    const auto& feed = builder.feeds_.at("input");
    ASSERT_EQ(feed.GetTensorTypeAndShapeInfo().GetElementCount(), float_input.size());
    const auto* values = feed.GetTensorData<float>();
    for (size_t i = 0; i < float_input.size(); ++i) EXPECT_EQ(values[i], float_input[i]);
    ::testing::Test::RecordProperty("input_values", nlohmann::json(float_input).dump());
    ::testing::Test::RecordProperty("quantization", nlohmann::json{
                                                        {"input_scale", input_params.scale},
                                                        {"input_zero_point", input_params.zero_point},
                                                        {"output_scale", output_params.scale},
                                                        {"output_zero_point", output_params.zero_point}}
                                                        .dump());
  };
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    ::testing::Test::RecordProperty("qnn_graph", graph.dump());
    AssertReduceMinGraph(graph, spec, spec.profile == ReduceMinProfile::QdqU8 ? 0x0408 : 0x0308,
                         input_params.scale, input_params.zero_point, output_params.scale, output_params.zero_point);
  };
  TestQDQModelAccuracy(float_model, qdq_model, options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance{}, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

}  // namespace

class QnnAcc_ReduceMin_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceMinSpec> {};

TEST_P(QnnAcc_ReduceMin_AccuracyTest, Case) {
  const auto& spec = GetParam();
  if (spec.profile == ReduceMinProfile::QdqU8) {
    RunReduceMinQDQAccuracy<uint8_t>(spec);
  } else {
    RunReduceMinQDQAccuracy<int8_t>(spec);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMin_AccuracyTest, ::testing::ValuesIn(kReduceMinHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

// Component: local translation and rejection

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

void InitializeReduceMeanAxesInitializer(const std::vector<int64_t>& axes) {
  MockInitSpec spec;
  spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  spec.dims = {static_cast<int64_t>(axes.size())};
  spec.raw_bytes.resize(axes.size() * sizeof(int64_t));
  if (!axes.empty()) std::memcpy(spec.raw_bytes.data(), axes.data(), spec.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(spec));
}

void AssertReduceMeanFp32Translation(int opset) {
  g_mock_init_reg.clear();
  if (opset == 18) InitializeReduceMeanAxesInitializer({0, 1});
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
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int context_token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1});
  std::vector<OrtNodeUnitIODef> inputs{input};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", 1)};
  if (opset == 18) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", {0, 1}));
  }
  auto node = MakeMockNodeUnit("ReduceMean", inputs, {output}, "reduce", "", opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto graph = wrapper->GetQnnJSONGraph();
  const auto& nodes = graph.at("graph").at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  // The emitter owns unique node names. The contract is the one connected
  // ReduceMean node, independent of the generated JSON key.
  SCOPED_TRACE(graph.dump());
  const auto reduce = nodes.begin().value();
  AssertQnnGraphNode(reduce, "ReduceMean", {"input"}, {"output"});
  AssertReduceMeanParameters(reduce, {0, 1}, 2, true);
  const auto& tensors = graph.at("graph").at("tensors");
  AssertQnnGraphTensor(tensors.at("input"), {2, 2}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), {1, 1}, QNN_DATATYPE_FLOAT_32);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

void AssertReduceMeanAxesRejection(bool empty_noop, const char* error) {
  g_mock_init_reg.clear();
  if (empty_noop) InitializeReduceMeanAxesInitializer({});
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            std::vector<int64_t>{empty_noop ? 0 : 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              empty_noop ? std::vector<int64_t>{2, 2} : std::vector<int64_t>{2, 1});
  auto node = MakeMockNodeUnit("ReduceMean", {input, axes}, {output}, "reduce", "", 18, 0,
                               {FakeOpAttr::MakeInt64("keepdims", 1),
                                FakeOpAttr::MakeInt64("noop_with_empty_axes", empty_noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceMean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(error), std::string::npos) << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

// These assert the common translation contract from CPU legacy cases; mock
// tensors do not execute their random inputs or establish CPU backend numerics.
TEST(QnnUnit_ReduceMean_OpBuilderTest, ReduceMeanOpset18) {
  AssertReduceMeanFp32Translation(18);
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, ReduceMeanOpset13) {
  AssertReduceMeanFp32Translation(13);
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, DynamicAxes_Rejected) {
  AssertReduceMeanAxesRejection(false, "must be an initializer");
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, EmptyAxesNoop_Rejected) {
  AssertReduceMeanAxesRejection(true, "does not support NoOp");
}

#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

void SetupReduceMinEmission(OpBuilderTestContext& ctx) {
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
}

void AssertReduceMinEmission(const ReduceMinSpec& spec, const std::vector<int64_t>& expected_axes) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupReduceMinEmission(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int context_token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce_min"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
  std::vector<OrtNodeUnitIODef> inputs{input};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims ? 1 : 0)};
  if (spec.opset >= 18) {
    g_mock_init_reg.AddTensorInt64("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  auto node = MakeMockNodeUnit("ReduceMin", inputs, {output}, "reduce", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  auto expected = spec;
  expected.axes = expected_axes;
  AssertReduceMinGraph(wrapper->GetQnnJSONGraph(), expected, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));  // Parameter, not a data input.
}

void AssertReduceMinAxesRejection(bool empty_noop) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  static int validation_calls;
  validation_calls = 0;
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ++validation_calls;
    return QNN_SUCCESS;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            std::vector<int64_t>{empty_noop ? 0 : 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              empty_noop ? std::vector<int64_t>{2, 2} : std::vector<int64_t>{2, 1});
  if (empty_noop) g_mock_init_reg.AddTensorInt64("axes", {0}, {});
  auto node = MakeMockNodeUnit("ReduceMin", {input, axes}, {output}, "reduce", "", 18, 0,
                               {FakeOpAttr::MakeInt64("noop_with_empty_axes", empty_noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(empty_noop ? "does not support NoOp" : "must be an initializer"),
            std::string::npos)
      << status.GetErrorMessage();
  EXPECT_EQ(validation_calls, 0);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

class QnnUnit_ReduceMin_OpBuilderTest : public ::testing::TestWithParam<ReduceMinSpec> {};

TEST_P(QnnUnit_ReduceMin_OpBuilderTest, EmitsMinWithAxesAndDeclaredFp32Shapes) {
  AssertReduceMinEmission(GetParam(), GetParam().axes);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceMin_OpBuilderTest, ::testing::ValuesIn(kReduceMinComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

TEST(QnnUnit_ReduceMin_EnhancementTest, NegativeAxesSorted_NoKeepDims) {
  AssertReduceMinEmission({"NegativeAxesSorted_NoKeepDims", ReduceMinProfile::Float, 18, {2, 3, 4}, {2}, {-1, 1}, false},
                          {1, 2});
}

TEST(QnnUnit_ReduceMin_EnhancementTest, EmptyAxes_DefaultAllDimensions) {
  AssertReduceMinEmission({"EmptyAxes_DefaultAllDimensions", ReduceMinProfile::Float, 18, {2, 2}, {1, 1}, {}}, {0, 1});
}

TEST(QnnUnit_ReduceMin_EnhancementTest, DynamicAxes_RejectedBeforeBackendValidation) {
  AssertReduceMinAxesRejection(false);
}

TEST(QnnUnit_ReduceMin_EnhancementTest, EmptyAxesNoOp_RejectedBeforeBackendValidation) {
  AssertReduceMinAxesRejection(true);
}

TEST(QnnUnit_ReduceMin_EnhancementTest, SharedAxesInitializer_EmitsConnectedReductions) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddTensorInt64("axes", {1}, {1});
  OpBuilderTestContext ctx;
  SetupReduceMinEmission(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int context_token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce_min_shared"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 3});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{1});
  auto intermediate = MakeMockIODef("intermediate", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 1});
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  // MockNodeUnit owns a global API override; keep only one holder alive.
  {
    auto first = MakeMockNodeUnit("ReduceMin", {input, axes}, {intermediate}, "first", "", 18, 0);
    const auto status = builder->AddToModelBuilder(*wrapper, first, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  {
    auto second = MakeMockNodeUnit("ReduceMin", {intermediate, axes}, {output}, "second", "", 18, 1);
    const auto status = builder->AddToModelBuilder(*wrapper, second, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 2u);
  size_t first_count = 0;
  size_t second_count = 0;
  for (const auto& node : nodes) {
    if (node.at("output_names") == nlohmann::json::array({"intermediate"})) {
      ++first_count;
      AssertReduceMinNode(node, "input", "intermediate", {1}, true);
    } else {
      ++second_count;
      AssertReduceMinNode(node, "intermediate", "output", {1}, true);
    }
  }
  EXPECT_EQ(first_count, 1u);
  EXPECT_EQ(second_count, 1u);
  AssertQnnGraphTensor(graph.at("tensors").at("input"), {2, 3}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(graph.at("tensors").at("intermediate"), {2, 1}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(graph.at("tensors").at("output"), {2, 1}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("intermediate").GetTensorType(), QNN_TENSOR_TYPE_NATIVE);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(g_mock_init_reg.name_to_vi.size(), 1u);
}

#endif  // non-minimal internal-symbol build

// Snapshot: axes, metadata and CPU-calibrated QDQ encoding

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
void RunReduceMeanQDQSnapshot(const ReduceMeanSpec& spec) {
  QuantParams<QType> output_params{};
  GetTestModelFn reference = [&](ModelTestBuilder& model) { BuildReduceMeanFp32Model(model, spec); };
  ASSERT_NO_FATAL_FAILURE(CalibrateReduceSnapshot<QType>(reference, spec.opset, output_params));
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceMeanInput(spec));
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput("ReduceMean", spec.opset);
  if (axes_input) InitializeReduceMeanAxesInitializer(spec.axes);
  const auto* in_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* out_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
  const auto* in_zp = RegisterReduceZeroPoint("input_zp", input_params.zero_point);
  const auto* out_zp = RegisterReduceZeroPoint("output_zp", output_params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QType, int8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", dtype, spec.shape, in_scale, in_zp)};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims ? 1 : 0)};
  if (axes_input) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, out_scale, out_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceMean", inputs, {output}, "reduce", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  ASSERT_EQ(graph.at("nodes").size(), 1u);
  const auto node = graph.at("nodes").begin().value();
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(node, "ReduceMean", {"input"}, {"output"}));
  ASSERT_NO_FATAL_FAILURE(AssertReduceMeanParameters(node, spec.axes, spec.shape.size(), spec.keepdims));
  constexpr auto qnn_dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto& tensors = graph.at("tensors");
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("input"), spec.shape, qnn_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, qnn_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertReduceMeanQuantization(tensors.at("input"), input_params.scale, input_params.zero_point));
  ASSERT_NO_FATAL_FAILURE(AssertReduceMeanQuantization(tensors.at("output"), output_params.scale, output_params.zero_point));
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reducemean");
}

void RunReduceMeanSnapshot(const ReduceMeanSpec& spec) {
  if (spec.signed_qdq)
    RunReduceMeanQDQSnapshot<int8_t>(spec);
  else
    RunReduceMeanQDQSnapshot<uint8_t>(spec);
}

template <typename QType>
void RunReduceMinQDQSnapshot(const ReduceMinSpec& spec) {
  const auto input = MakeReduceMinInput<TestInputDef<float>>(spec);
  const auto input_params = GetTestInputQuantParams<QType>(input);
  QuantParams<QType> output_params{};
  std::vector<float> input_values;
  ASSERT_NO_FATAL_FAILURE(CalibrateReduceSnapshot<QType>(BuildReduceMinFp32Model(spec, input), spec.opset,
                                                         output_params, &input_values));
  ASSERT_FALSE(input_values.empty());
  const float minimum = *std::min_element(input_values.begin(), input_values.end());
  const auto expected = QuantParams<QType>::Compute(minimum, minimum);
  EXPECT_FLOAT_EQ(output_params.scale, expected.scale);
  EXPECT_EQ(output_params.zero_point, expected.zero_point);
  g_mock_init_reg.clear();
  if (spec.opset >= 18) g_mock_init_reg.AddTensorInt64("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
  const auto* in_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* out_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
  const auto* in_zp = RegisterReduceZeroPoint("input_zp", input_params.zero_point);
  const auto* out_zp = RegisterReduceZeroPoint("output_zp", output_params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QType, int8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", dtype, spec.input_shape, in_scale, in_zp)};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims ? 1 : 0)};
  if (spec.opset >= 18) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, out_scale, out_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceMin", inputs, {output}, "reduce", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  ASSERT_EQ(graph.at("nodes").size(), 1u);
  ASSERT_NO_FATAL_FAILURE(AssertReduceMinNode(graph.at("nodes").begin().value(), "input", "output", spec.axes, spec.keepdims));
  const auto& tensors = graph.at("tensors");
  constexpr auto qnn_dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, qnn_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, qnn_dtype));
  for (const auto* name : {"input", "output"}) {
    const auto& params = std::string(name) == "input" ? input_params : output_params;
    const auto& quant = tensors.at(name).at("quant_params");
    EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").template get<float>(), params.scale);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
  }
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reducemin");
}

void RunReduceMinSnapshot(const ReduceMinSpec& spec) {
  if (spec.profile == ReduceMinProfile::QdqS8)
    RunReduceMinQDQSnapshot<int8_t>(spec);
  else
    RunReduceMinQDQSnapshot<uint8_t>(spec);
}

}  // namespace

class QnnSnapshot_ReduceMin_OpBuilderTest : public ::testing::TestWithParam<ReduceMinSpec> {};
TEST_P(QnnSnapshot_ReduceMin_OpBuilderTest, Case) { RunReduceMinSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMin_OpBuilderTest, ::testing::ValuesIn(GetReduceMinSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceMean_OpBuilderTest : public ::testing::TestWithParam<ReduceMeanSpec> {};
TEST_P(QnnSnapshot_ReduceMean_OpBuilderTest, Case) { RunReduceMeanSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMean_OpBuilderTest, ::testing::ValuesIn(GetReduceMeanSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

#endif  // non-minimal internal-symbol build

// Session Snapshot: one actual QDQ selection representative per operator

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

namespace {

// Snapshot metadata must use the actual CPU float outputs, just as
// TestQDQModelAccuracy does. An analytic mean or fixed scale would change parity.
template <typename QType>
void MakeReduceMeanOutputQuantParams(const ReduceMeanSpec& spec,
                                     std::vector<QuantParams<QType>>& output_qparams) {
  ModelTestBuilder helper;
  BuildReduceMeanFp32Model(helper, spec);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain);
    import->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string serialized;
  helper.model_.SerializeToString(&serialized);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(serialized, "f32_model_logger", helper.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  output_qparams.clear();
  for (const auto& output : outputs) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    output_qparams.push_back(GetDataQuantParams<QType>(
        gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
  }
}

template <typename QType>
void RunReduceMeanQDQSessionSnapshot(const ReduceMeanSpec& spec) {
  auto options = MakeReduceMeanProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  std::vector<QuantParams<QType>> output_params;
  ASSERT_NO_FATAL_FAILURE(MakeReduceMeanOutputQuantParams<QType>(spec, output_params));
  auto build = [&](ModelTestBuilder& builder) { BuildReduceMeanQDQModel<QType>(builder, spec, output_params); };
  auto check = [&](const nlohmann::json& graph) { AssertReduceMeanSessionGraph<QType>(graph, spec, output_params); };
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/reducemean", check);
}

}  // namespace

class QnnSnapshot_ReduceMean_SessionTest : public QnnHTPBackendTests,
                                           public ::testing::WithParamInterface<ReduceMeanSpec> {};
TEST_P(QnnSnapshot_ReduceMean_SessionTest, Case) {
  if (GetParam().signed_qdq)
    RunReduceMeanQDQSessionSnapshot<int8_t>(GetParam());
  else
    RunReduceMeanQDQSessionSnapshot<uint8_t>(GetParam());
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMean_SessionTest, ::testing::ValuesIn(GetReduceMeanSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

template <typename QType>
void RunReduceMinQDQSessionSnapshot(const ReduceMinSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";  // Match the Accuracy helper default.
#endif
  const auto input = MakeReduceMinInput<TestInputDef<float>>(spec);
  const auto input_params = GetTestInputQuantParams<QType>(input);
  QuantParams<QType> output_params;
  auto build_float = BuildReduceMinFp32Model(spec, input);
  auto build_qdq = BuildReduceMinQDQModel(spec, input, input_params);
  GetTestModelFn build_session = [&](ModelTestBuilder& builder) {
    ModelTestBuilder float_builder;
    build_float(float_builder);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}}) {
      auto* opset = float_builder.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    float_builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string model_data;
    ASSERT_TRUE(float_builder.model_.SerializeToString(&model_data));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model_data, "reducemin_snapshot_f32", float_builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    EXPECT_EQ(info.GetShape(), spec.output_shape);
    const gsl::span<const float> values(outputs[0].GetTensorData<float>(), info.GetElementCount());
    output_params = GetDataQuantParams<QType>(values);
    std::vector<QuantParams<QType>> params{output_params};
    build_qdq(builder, params);
    const auto& reference = float_builder.feeds_.at("input");
    const auto& actual = builder.feeds_.at("input");
    ASSERT_EQ(actual.GetTensorTypeAndShapeInfo().GetElementCount(), reference.GetTensorTypeAndShapeInfo().GetElementCount());
    const auto count = reference.GetTensorTypeAndShapeInfo().GetElementCount();
    for (size_t i = 0; i < count; ++i) EXPECT_EQ(actual.GetTensorData<float>()[i], reference.GetTensorData<float>()[i]);
  };
  auto check_graph = [&](const nlohmann::json& graph) {
    ::testing::Test::RecordProperty("qnn_graph", graph.dump());
    AssertReduceMinGraph(graph, spec, spec.profile == ReduceMinProfile::QdqU8 ? 0x0408 : 0x0308,
                         input_params.scale, input_params.zero_point, output_params.scale, output_params.zero_point);
  };
  // Preserve the existing session golden key while restoring the legacy runtime case ID.
  AssertSessionSnapshotJson(build_session, options, spec.opset, "Opset18_QdqU8",
                            "session_snapshot/builder/opbuilder/reducemin", check_graph);
}

}  // namespace

class QnnSnapshot_ReduceMin_SessionTest : public ::testing::TestWithParam<ReduceMinSpec> {};

TEST_P(QnnSnapshot_ReduceMin_SessionTest, Case) {
  const auto& spec = GetParam();
  if (spec.profile == ReduceMinProfile::QdqU8) {
    RunReduceMinQDQSessionSnapshot<uint8_t>(spec);
  } else {
    RunReduceMinQDQSessionSnapshot<int8_t>(spec);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMin_SessionTest, ::testing::ValuesIn(GetReduceMinSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

#endif  // non-minimal internal-symbol build

}  // namespace test
}  // namespace onnxruntime
