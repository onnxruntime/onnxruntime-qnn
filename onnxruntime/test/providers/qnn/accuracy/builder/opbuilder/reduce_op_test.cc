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
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"

namespace onnxruntime::test {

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
