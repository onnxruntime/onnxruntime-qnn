// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <fstream>
#include "test/providers/qnn/test_support/builder/opbuilder/scatternd/scatternd_utils.h"

namespace onnxruntime::test {

namespace {
void AssertScatterNDAccuracy(const ScatterNDSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");

  // Use a fresh case-owned directory. QNN_DUMP_ONNX remains independent.
  const QnnScopedTempDir temporary;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temporary.path();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();

  RunQnnModelTest(BuildScatterNDModel(spec.reduction), options, kScatterNDOpset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)});

  if (::testing::Test::HasFailure()) return;
  std::vector<std::filesystem::path> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  ASSERT_EQ(graphs.size(), 1u) << directory;
  std::ifstream stream(graphs.front());
  ASSERT_TRUE(stream.good()) << graphs.front();
  const auto graph = nlohmann::json::parse(stream);

  AssertScatterNDGraph(graph, spec);
}
}  // namespace

class QnnAcc_ScatterND_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_ScatterND_AccuracyTest, Int64DynamicNone) {
  AssertScatterNDAccuracy(kScatterNDSpecs[0]);
}

TEST_F(QnnAcc_ScatterND_AccuracyTest, Int64DynamicAdd) {
  AssertScatterNDAccuracy(kScatterNDSpecs[1]);
}

TEST_F(QnnAcc_ScatterND_AccuracyTest, Int64DynamicMul) {
  AssertScatterNDAccuracy(kScatterNDSpecs[2]);
}

}  // namespace onnxruntime::test

#endif
