// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    +(defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reciprocal/reciprocal_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Each numerical fallback retains its partner's structural checks.
template <typename Run, typename Check>
void RunAccuracyWithQnnGraphAssertions(ProviderOptions options, Run run, Check check) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  const auto temp = std::filesystem::temp_directory_path() /
                    ("qnn_accuracy_" + std::string(info->test_suite_name()) + "." + info->name());
  std::error_code ec;
  std::filesystem::remove_all(temp, ec);
  ASSERT_TRUE(std::filesystem::create_directories(temp, ec)) << ec.message();
  const auto cleanup = gsl::finally([&] { std::filesystem::remove_all(temp, ec); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = temp.string();
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temp;
  ASSERT_NO_FATAL_FAILURE(run(options));
  if (::testing::Test::HasFailure()) return;
  nlohmann::json graph;
  ASSERT_NO_FATAL_FAILURE(ReadQnnGraphDump(directory, graph));
  ASSERT_NO_FATAL_FAILURE(check(graph));
}

}  // namespace

class QnnAcc_Reciprocal_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<ReciprocalSpec> {};

TEST_P(QnnAcc_Reciprocal_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakeReciprocalProviderOptions(spec);
  if (mode == "u8") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const auto f32 = BuildReciprocalFp32Model(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "float32") {
      RunQnnModelTest(f32, qnn_options, spec.opset,
                      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5)});
    } else if (mode == "float16") {
      TestFp16ModelAccuracy(f32, BuildReciprocalFp16Model(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else TestQDQModelAccuracy(f32, BuildReciprocalQDQModel<uint8_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All); }, [&spec](const nlohmann::json& graph) { AssertReciprocalGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Reciprocal_AccuracyTest, ::testing::ValuesIn(kReciprocalSpecs),
    [](const ::testing::TestParamInfo<ReciprocalSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
