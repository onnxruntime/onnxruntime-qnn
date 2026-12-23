// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"

namespace onnxruntime {
namespace test {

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

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
