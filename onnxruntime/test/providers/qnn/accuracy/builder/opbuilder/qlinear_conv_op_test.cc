// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <filesystem>
#include <functional>

#include "test/providers/qnn/test_support/builder/opbuilder/qlinear_conv/qlinearconv_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void RunQLinearConvAccuracy(const QLinearConvSpec& spec) {
  const auto graph_directory = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(graph_directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0) {
      ASSERT_TRUE(std::filesystem::remove(entry.path()));
    }
  }
  ProviderOptions options;
  options["backend_type"] = "htp";
  options["offload_graph_io_quantization"] = "0";
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = graph_directory.string();
  std::function<void(const Ort::Session&)> graph_verifier = [&](const Ort::Session&) {
    ASSERT_NO_FATAL_FAILURE(AssertQLinearConvGraphDump(graph_directory, spec));
  };
  EPVerificationParams verification;
  verification.ep_node_assignment = ExpectedEPNodeAssignment::All;
  verification.tensor_verifier = ElementwiseAbsoluteVerifier{0.05f};
  verification.graph_verifier = &graph_verifier;
  // Preserve original helper skips, options, model/data and CPU oracle API.
  // The qualified Linux profile links pinned ORT1.30 generic CPU arithmetic;
  // this test does not change the oracle, range or original tolerance.
  RunQnnModelTest(BuildQLinearConvModel(spec), options, spec.opset, verification);
}

}  // namespace

class QnnAcc_QLinearConv_AccuracyTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<QLinearConvSpec> {};

TEST_P(QnnAcc_QLinearConv_AccuracyTest, Case) {
  RunQLinearConvAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_QLinearConv_AccuracyTest, ::testing::ValuesIn(kQLinearConvSpecs),
    [](const ::testing::TestParamInfo<QLinearConvSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // Accuracy and legacy HTP compile gates
