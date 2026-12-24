// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <string>
#include <functional>
#include <optional>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_utils.h"

namespace onnxruntime {
namespace test {

// Retain the legacy backend-availability SetUp, as well as numerical-helper skips.
class QnnAcc_Mean_AccuracyTest : public QnnHTPBackendTests,
                                 public ::testing::WithParamInterface<MeanSpec> {};

TEST_P(QnnAcc_Mean_AccuracyTest, Case) {
  const auto& spec = GetParam();
  auto options = MakeMeanProviderOptions(spec);
  QnnScopedTempDir staging;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : staging.path();
  const auto previous_write_times = GetQnnGraphDumpWriteTimes(directory);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::optional<QuantParams<uint8_t>> output_qparams;
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphDump(directory, graph, previous_write_times));
    AssertMeanGraph(graph, spec, output_qparams);
  };
  if (spec.qdq) {
    TestQDQModelAccuracy(BuildMeanFp32Model(spec), BuildMeanQDQModel(spec, &output_qparams),
                         options, spec.opset, ExpectedEPNodeAssignment::All, QDQTolerance(),
                         OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
  } else {
    RunQnnModelTest(BuildMeanFp32Model(spec), options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All,
                                         ElementwiseAbsoluteVerifier(1e-5f), &checker});
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Mean_AccuracyTest, ::testing::ValuesIn(kMeanSpecs),
    [](const ::testing::TestParamInfo<MeanSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
