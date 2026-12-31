// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <filesystem>
#include <fstream>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/identity/identity_utils.h"

namespace onnxruntime::test {

class QnnAcc_Identity_AccuracyTest : public QnnHTPBackendTests,
                                     public ::testing::WithParamInterface<IdentitySpec> {};

TEST_P(QnnAcc_Identity_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const bool qdq = spec.kind == IdentityDataKind::QDQUint8;
  ProviderOptions options{{"backend_type", "htp"}};
  if (qdq) {
    options["offload_graph_io_quantization"] = "0";
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto temporary = std::filesystem::temp_directory_path() / ("qnn_identity_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove_all(directory, error);
    }
  } cleanup{temporary};
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temporary;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  if (qdq) {
    TestQDQModelAccuracy(BuildIdentityFloatModel(spec), BuildQDQIdentityModel(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  } else {
    auto build = spec.kind == IdentityDataKind::Int32 ? BuildIdentityInt32Model(spec) : BuildIdentityFloatModel(spec);
    RunQnnModelTest(build, options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)});
  }
  if (::testing::Test::HasFailure()) return;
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
  if (qdq) {
    AssertIdentityQdqSessionGraph(graph, spec);
  } else {
    AssertIdentityTransposeGraph(graph, spec, "input_defs_1_0", "Y");
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Identity_AccuracyTest, ::testing::ValuesIn(kIdentitySpecs),
    [](const ::testing::TestParamInfo<IdentitySpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif
