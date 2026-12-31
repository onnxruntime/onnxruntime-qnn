// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <fstream>
#include "test/providers/qnn/test_support/builder/opbuilder/lrn/lrn_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Accuracy-only dump reader; exactly one fresh partition is required.
void GetLRNGraphDump(const std::filesystem::path& directory, nlohmann::json& graph) {
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0 &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u) << directory;
  std::ifstream stream(dumps[0]);
  ASSERT_TRUE(stream.good());
  graph = nlohmann::json::parse(stream);
}

}  // namespace

class QnnAcc_LRN_AccuracyTest : public QnnHTPBackendTests,
                                public ::testing::WithParamInterface<LrnSpec> {};

TEST_P(QnnAcc_LRN_AccuracyTest, Case) {
  const auto& spec = GetParam();
  if (std::string(spec.name) == "LRNSize3") {
    QNN_SKIP_TEST_ON_ARM64("QDQ accuracy below tolerance on v79 and v81 devices");
  } else if (std::string(spec.name) == "LRNSize5") {
    QNN_SKIP_TEST_ON_AARCH64("QDQ accuracy below tolerance on v79 device");
  }
  const auto input = MakeLRNInput(spec);
  const auto directory = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0) {
      ASSERT_TRUE(std::filesystem::remove(entry.path())) << entry.path();
    }
  }
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"dump_json_qnn_graph", "1"}, {"json_qnn_graph_dir", directory.string()}};
  std::vector<QuantParams<uint8_t>> output_params;
  std::function<void(const Ort::Session&)> check = [&](const Ort::Session&) {
    ASSERT_EQ(output_params.size(), 1u);
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(GetLRNGraphDump(directory, graph));
    ASSERT_NO_FATAL_FAILURE(AssertLRNQDQU8Graph(graph, spec, GetTestInputQuantParams<uint8_t>(input), output_params[0]));
  };
  // Keep the legacy three-run verifier and all its effective defaults,
  // including v68 gating, output-range derivation, assignment and tolerance.
  TestQDQModelAccuracy(BuildLRNFp32Model(input, spec), BuildLRNQDQU8Model(input, spec, &output_params),
                       options, 13, ExpectedEPNodeAssignment::All, QDQTolerance(),
                       OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_LRN_AccuracyTest, ::testing::ValuesIn(kLrnSessionSpecs),
    [](const ::testing::TestParamInfo<LrnSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
