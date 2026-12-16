// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
void RunReduceMeanAccuracy(const ReduceMeanSpec& spec) {
  auto options = ReduceMeanProviderOptions();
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
  auto float_model = [&spec](ModelTestBuilder& builder) { BuildReduceMeanFloatModel(builder, spec); };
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
    RunReduceMeanAccuracy<int8_t>(GetParam());
  else
    RunReduceMeanAccuracy<uint8_t>(GetParam());
}
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMean_AccuracyTest, ::testing::ValuesIn(kReduceMeanSpecs),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
void RunReduceMinAccuracy(const ReduceMinSpec& spec) {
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
  auto build_float = MakeReduceMinFloatModelFn(spec, input);
  GetTestModelFn float_model = [&](ModelTestBuilder& builder) {
    build_float(builder);
    const auto& feed = builder.feeds_.at("input");
    const auto* values = feed.GetTensorData<float>();
    float_input.assign(values, values + feed.GetTensorTypeAndShapeInfo().GetElementCount());
  };
  auto build_qdq = MakeReduceMinQdqModelFn(spec, input, input_params);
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
    RunReduceMinAccuracy<uint8_t>(spec);
  } else {
    RunReduceMinAccuracy<int8_t>(spec);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMin_AccuracyTest, ::testing::ValuesIn(kReduceMinHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build on legacy HTP platforms
