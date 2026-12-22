// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/quantizelinear_utils.h"

namespace onnxruntime {
namespace test {

class QnnAcc_SimpleOp_Accuracy_SumTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<SimpleSumSpec> {};

TEST_P(QnnAcc_SimpleOp_Accuracy_SumTest, Case) {
  const auto& spec = GetParam();
  const auto options = SimpleSumProviderOptions();
  if (spec.uint16) {
    TestQDQModelAccuracy(BuildSimpleSumF32(spec), BuildSimpleSumQDQ<uint16_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  } else {
    TestQDQModelAccuracy(BuildSimpleSumF32(spec), BuildSimpleSumQDQ<uint8_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_SimpleOp_Accuracy_SumTest, ::testing::ValuesIn(kSimpleSumSpecs),
    [](const ::testing::TestParamInfo<SimpleSumSpec>& i) { return std::string(i.param.name); });

class QnnAcc_SimpleOp_Accuracy_QuantizeLinearTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_SimpleOp_Accuracy_QuantizeLinearTest, QuantizeLinearU8TransposeDefaultPerm) {
  const auto& spec = kQuantizeLinearTransposeU8Spec;
  auto options = MakeQuantizeLinearProviderOptions();
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto temporary = std::filesystem::temp_directory_path() / ("qnn_quantizelinear_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  auto cleanup = gsl::finally([&temporary]() {
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
  });
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temporary;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const std::function<void(const Ort::Session&)> assignment = [](const Ort::Session& session) {
    EXPECT_GT(CountAssignedNodes(session, "QNNExecutionProvider"), 0u);
  };
  // Same model, All assignment and default absolute1e-5 as QuantAccuracyTest.
  // RunQnnModelTest retains its Linux ARM64/v68 helper skip policy.
  RunQnnModelTest(BuildQuantizeLinearTransposeU8Model(), options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{}, &assignment});
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFailure()) return;
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos) {
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u);
  std::ifstream stream(dumps.front());
  ASSERT_TRUE(stream.is_open());
  nlohmann::json graph;
  stream >> graph;
  ASSERT_NO_FATAL_FAILURE(AssertQuantizeLinearTransposeU8Graph(graph));
}

}  // namespace test
}  // namespace onnxruntime
#endif
