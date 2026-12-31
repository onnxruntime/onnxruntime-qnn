// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_l2_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_max_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_mean_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_min_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_sum_util.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime::test {

namespace {

// Accuracy owns its float reference and QDQ model builders.
inline GetTestModelFn BuildReduceL2Fp32Model(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", MakeReduceL2Input(spec));
    RecordReduceL2InputData(builder);
    std::vector<std::string> inputs{"input"};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.MakeOutput("output");
    builder.AddNode("reduce", "ReduceL2", inputs, {"output"}, "", attrs);
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReduceL2QDQModel(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& output_params) {
    const auto input_def = MakeReduceL2Input(spec);
    MakeTestInput<float>(builder, "input", input_def);
    const auto input_params = GetTestInputQuantParams<QType>(input_def);
    RecordReduceL2InputData(builder);
    ASSERT_EQ(output_params.size(), 1u);
    ::testing::Test::RecordProperty("reduce_quantization", nlohmann::json{
                                                               {"input", {{"scale", input_params.scale}, {"zero_point", static_cast<int64_t>(input_params.zero_point)}}},
                                                               {"output", {{"scale", output_params[0].scale}, {"zero_point", static_cast<int64_t>(output_params[0].zero_point)}}}}
                                                               .dump());
    const auto input_qdq = AddQDQNodePair<QType>(builder, "qdq_in", "input", input_params.scale,
                                                 input_params.zero_point, spec.use_ms_domain_qdq);
    std::vector<std::string> inputs{input_qdq};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.AddNode("reduce", "ReduceL2", inputs, {"reduce_out"}, "", attrs);
    AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_out", "reduce_out", output_params[0].scale,
                                                 output_params[0].zero_point, spec.use_ms_domain_qdq);
  };
}

// Public JSON/Ort assertions also compile in Accuracy builds without internal-symbol access.
template <typename AssertGraph>
inline void AssertReduceL2GraphDump(const std::filesystem::path& dump_dir, AssertGraph assert_graph) {
  std::vector<std::filesystem::path> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  ASSERT_EQ(graphs.size(), 1u) << "Expected the current inference to emit exactly one QNN graph in " << dump_dir;
  std::ifstream input(graphs[0]);
  ASSERT_TRUE(input.is_open());
  const auto graph = nlohmann::json::parse(input);
  assert_graph(graph);
}

inline void AssertReduceL2SharedAxesOutput(const std::vector<Ort::Value>& outputs) {
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto& scenario = kReduceL2SharedAxesSpec;
  ASSERT_EQ(info.GetShape(), MakeReduceL2OutputShape(scenario.reduction));
  ASSERT_EQ(info.GetElementCount(), scenario.expected_output.size());
  const float* data = outputs[0].GetTensorData<float>();
  for (size_t i = 0; i < scenario.expected_output.size(); ++i) {
    EXPECT_TRUE(std::isfinite(data[i]));
    EXPECT_NEAR(data[i], scenario.expected_output[i], scenario.absolute_tolerance);
  }
}

// Reuse the maintained testcase artifact directory. Remove only previous QNN JSON
// dumps in this testcase's own directory so a failed writer cannot reuse stale output.
std::filesystem::path SetupReduceL2AccuracyGraphDump() {
  const auto dump_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.rfind("QNNExecutionProvider_", 0) == 0) {
      std::filesystem::remove(entry.path());
    }
  }
  return dump_dir;
}

template <typename QType>
void RunReduceL2QDQAccuracy(const ReduceL2Spec& s) {
  const auto dump_dir = SetupReduceL2AccuracyGraphDump();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"json_qnn_graph_dir", dump_dir.string()}};
  std::vector<QuantParams<QType>> output_params;
  std::string graph_output_name;
  const auto build_qdq = BuildReduceL2QDQModel<QType>(s);
  // Capture the maintained helper's actual CPU-derived output QDQ parameters.
  // Structural assertions must check the model that ran, without another inference.
  const GetTestQDQModelFn<QType> build_model = [&](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    ASSERT_NO_FATAL_FAILURE(build_qdq(builder, params));
    ASSERT_EQ(builder.graph_->output_size(), 1);
    graph_output_name = builder.graph_->output(0).name();
    output_params = params;
  };
  TestQDQModelAccuracy(BuildReduceL2Fp32Model(s), build_model, options, s.opset,
                       ExpectedEPNodeAssignment::All, QDQTolerance());
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  const auto input = GetTestInputQuantParams<QType>(MakeReduceL2Input(s));
  ASSERT_EQ(output_params.size(), 1u);
  AssertReduceL2GraphDump(dump_dir, [&](const nlohmann::json& graph) {
    AssertReduceL2Graph(graph, s, input.scale, input.zero_point, output_params[0].scale, output_params[0].zero_point, true,
                        graph_output_name);
  });
}

}  // namespace

// Inherit the legacy fixture and preserve the maintained accuracy helper defaults.
class QnnAcc_ReduceL2_Accuracy_QDQTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<ReduceL2Spec> {};

TEST_P(QnnAcc_ReduceL2_Accuracy_QDQTest, Case) {
  const auto& s = GetParam();
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceL2QDQAccuracy<uint8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceL2QDQAccuracy<int8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceL2QDQAccuracy<uint16_t>(s);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceL2_Accuracy_QDQTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceL2_Accuracy_SharedAxesTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_ReduceL2_Accuracy_SharedAxesTest, SharedAxesInitializer_TwoReductions) {
  const auto dump_dir = SetupReduceL2AccuracyGraphDump();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"dump_json_qnn_graph", "1"}, {"json_qnn_graph_dir", dump_dir.string()}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  ModelTestBuilder builder;
  BuildReduceL2SharedAxesModel()(builder);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto* version = builder.model_.add_opset_import();
  version->set_domain("");
  version->set_version(kReduceL2SharedAxesSpec.reduction.opset);
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model;
  ASSERT_TRUE(builder.model_.SerializeToString(&model));
  std::vector<Ort::Value> cpu_outputs;
  InferenceModelCPU(model, "ReduceL2_shared_axes_cpu", builder.feeds_, cpu_outputs);
  AssertReduceL2SharedAxesOutput(cpu_outputs);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  std::vector<Ort::Value> qnn_outputs;
  InferenceModel(model, "ReduceL2_shared_axes_qnn", options, ExpectedEPNodeAssignment::All,
                 builder.feeds_, qnn_outputs);
  AssertReduceL2SharedAxesOutput(qnn_outputs);
  if (::testing::Test::HasFatalFailure()) return;
  AssertReduceL2GraphDump(dump_dir, [](const nlohmann::json& graph) {
    AssertReduceL2SharedAxesGraph(graph);
  });
}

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
    const auto dump_directory = QNNTestEnvironment::GetInstance().dump_json()
                                    ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                                    : directory;
    for (const auto& entry : std::filesystem::directory_iterator(dump_directory)) {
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

// Local graph-dump staging follows the maintained Accuracy graph-checker pattern.
// Helper-default skips run before staging; callers keep their original execution helpers.
struct ReduceAccuracyDump {
  const bool keep_dump = QNNTestEnvironment::GetInstance().dump_json();
  std::filesystem::path directory;
  ReduceAccuracyDump() {
    if (keep_dump) {
      // TestQDQModelAccuracy selects this same directory when QNN_DUMP_JSON is set.
      directory = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
      return;
    }
    const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    directory = std::filesystem::temp_directory_path() / ("qnn_reduce_accuracy_" + slot);
    std::filesystem::create_directories(directory);
  }
  ~ReduceAccuracyDump() {
    if (!keep_dump) {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  }
  void AssertGraph(const std::function<void(const nlohmann::json&)>& assertion) const {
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

template <typename QType, typename GraphCheck>
void RunReduceQDQAccuracy(const GetTestModelFn& build_float, const GetTestQDQModelFn<QType>& build_qdq,
                          ProviderOptions options, int opset, QDQTolerance tolerance, GraphCheck check_graph) {
  const auto assignment = ExpectedEPNodeAssignment::All;
  ReduceAccuracyDump dump;
  options["json_qnn_graph_dir"] = dump.directory.string();
  std::vector<QuantParams<QType>> output_params;
  auto checked_build = [&](ModelTestBuilder& model, std::vector<QuantParams<QType>>& params) {
    output_params = params;  // Actual CPU-derived params supplied by the maintained helper.
    build_qdq(model, params);
  };
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertGraph([&](const nlohmann::json& graph) { check_graph(graph, output_params); });
  };
  TestQDQModelAccuracy<QType>(build_float, checked_build, options, opset, assignment, tolerance,
                              OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

void RunReduceSumFp32Accuracy(const ReduceSumSpec& spec) {
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  auto options = MakeReduceSumProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  ReduceAccuracyDump dump;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = dump.directory.string();
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertGraph([&](const nlohmann::json& graph) { AssertReduceSumGraph(graph, spec, QNN_DATATYPE_FLOAT_32); });
  };
  RunQnnModelTest(BuildReduceSumFp32Model(spec), options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.03f), &checker});
}

template <typename QType>
void RunReduceMaxQDQAccuracy(const ReduceMaxSpec& spec) {
  const auto options = MakeReduceMaxProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceMaxInput(spec));
  const auto tolerance = QDQTolerance();
  RunReduceQDQAccuracy<QType>(BuildReduceMaxFp32Model(spec), BuildReduceMaxQDQModel<QType>(spec),
                              options, spec.opset, tolerance,
                              [&](const auto& graph, const auto& output_params) {
                                AssertReduceMaxQDQGraph(graph, spec, input_params, output_params);
                              });
}

template <typename QType>
void RunReduceSumQDQAccuracy(const ReduceSumSpec& spec) {
  const auto options = MakeReduceSumProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceSumInput(spec));
  const auto tolerance = spec.tie_rounding_tolerance ? GetV79OrLaterTieRoundingTolerance(8) : QDQTolerance();
  RunReduceQDQAccuracy<QType>(BuildReduceSumFp32Model(spec), BuildReduceSumQDQModel<QType>(spec),
                              options, spec.opset, tolerance,
                              [&](const auto& graph, const auto& output_params) {
                                AssertReduceSumQDQGraph(graph, spec, input_params, output_params);
                              });
}

}  // namespace

class QnnAcc_ReduceMax_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceMaxSpec> {};
TEST_P(QnnAcc_ReduceMax_AccuracyTest, Case) {
  const auto& spec = GetParam();
  if (spec.profile == ReduceMaxProfile::S8) {
    RunReduceMaxQDQAccuracy<int8_t>(spec);
  } else {
    RunReduceMaxQDQAccuracy<uint8_t>(spec);
  }
}
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMax_AccuracyTest, ::testing::ValuesIn(kReduceMaxHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceMaxSpec>& info) { return std::string(info.param.case_id); });

class QnnAcc_ReduceSum_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceSumSpec> {};
TEST_P(QnnAcc_ReduceSum_AccuracyTest, Case) {
  const auto& spec = GetParam();
  if (spec.profile == ReduceSumProfile::Fp32AsFp16) {
    RunReduceSumFp32Accuracy(spec);
    return;
  }
  if (spec.profile == ReduceSumProfile::S8) {
    RunReduceSumQDQAccuracy<int8_t>(spec);
  } else {
    RunReduceSumQDQAccuracy<uint8_t>(spec);
  }
}
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceSum_AccuracyTest, ::testing::ValuesIn(kReduceSumHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSumSpec>& info) { return std::string(info.param.case_id); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
