// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <functional>

#include "gtest/gtest.h"

#define QNN_TAN_G06_SESSION_HELPERS
#include "test/providers/qnn/test_support/builder/opbuilder/tan/tan_utils.h"
#undef QNN_TAN_G06_SESSION_HELPERS

namespace onnxruntime::test {
namespace {

void SetupTanGraphDump(const QnnScopedTempDir& temp_dir, std::filesystem::path& path) {
  path = temp_dir.path();
  if (!QNNTestEnvironment::GetInstance().dump_json()) return;
  // With diagnostic dumping enabled, the maintained runner uses this same
  // testcase directory. Clear only previous graph dumps owned by this case.
  path = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(path)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0) {
      ASSERT_TRUE(std::filesystem::remove(entry.path())) << entry.path();
    }
  }
}

template <typename QuantType>
void RunTanQDQAccuracy() {
  const auto input = MakeTanInput(true);
  QnnScopedTempDir dump;
  std::filesystem::path graph_dir;
  ASSERT_NO_FATAL_FAILURE(SetupTanGraphDump(dump, graph_dir));
  ProviderOptions options{{"backend_type", "htp"},
                          {"offload_graph_io_quantization", "0"},
                          {"dump_json_qnn_graph", "1"},
                          {"json_qnn_graph_dir", graph_dir.string()}};
  QuantParams<QuantType> output_params{};
  const auto input_encoding = MakeTanBoundaryEncoding(GetTestInputQuantParams<QuantType>(input));
  std::function<void(const Ort::Session&)> assert_graph = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(ReadTanGraph(graph_dir, graph));
    ASSERT_NO_FATAL_FAILURE(AssertTanGraph(graph, false, input_encoding, MakeTanBoundaryEncoding(output_params)));
  };
  TestQDQModelAccuracy(BuildTanFp32Model(input), BuildTanQDQModel(input, output_params), options, kTanQDQOpset,
                       ExpectedEPNodeAssignment::All, QDQTolerance(), ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt,
                       &assert_graph);
}

}  // namespace

class QnnAcc_Tan_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Tan_AccuracyTest, Fp32) {
  QNN_SKIP_TEST_ON_ARM64("Accuracy drop is high on ARM64/AARCH64");
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  QnnScopedTempDir dump;
  std::filesystem::path graph_dir;
  ASSERT_NO_FATAL_FAILURE(SetupTanGraphDump(dump, graph_dir));
  ProviderOptions options{{"backend_type", "htp"},
                          {"enable_htp_fp16_precision", "1"},
                          {"dump_json_qnn_graph", "1"},
                          {"json_qnn_graph_dir", graph_dir.string()}};
#if defined(__linux__) && !defined(__aarch64__)
  // Use v73 (SM8550) so FP32 is accepted; v68 (SM8350) rejects FP32 tensors.
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8550);
#endif
  const std::function<void(const Ort::Session&)> assert_graph = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(ReadTanGraph(graph_dir, graph));
    ASSERT_NO_FATAL_FAILURE(AssertTanGraph(graph, false));
  };
  // FP16 precision on the HTP simulator (SM8550/v73) degrades absolute error to ~1.7e-3.
  RunQnnModelTest(BuildTanFp32Model(MakeTanInput(false)), options, kTanFp32Opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(2e-3f), &assert_graph});
}

TEST_F(QnnAcc_Tan_AccuracyTest, QDQU8) {
  RunTanQDQAccuracy<uint8_t>();
}

TEST_F(QnnAcc_Tan_AccuracyTest, QDQU16) {
  RunTanQDQAccuracy<uint16_t>();
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
