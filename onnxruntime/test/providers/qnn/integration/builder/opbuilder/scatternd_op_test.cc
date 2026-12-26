// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include "test/providers/qnn/test_support/builder/opbuilder/scatternd/scatternd_utils.h"

namespace onnxruntime::test {

namespace {
void AssertScatterNDFallback(const char* reduction) {
  ProviderOptions options{{"backend_type", "htp"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  TryEnableQNNSaver(options);
  std::unique_ptr<ModelAndBuilder> model;
  // ONNX first specifies max/min at opset 18; pinned legacy parity holds when only the import changes.
  CreateModelInMemory(model, BuildScatterNDModel(reduction), 18);
  auto& environment = QNNTestEnvironment::GetInstance();
  if (environment.dump_onnx()) {
    const auto path = environment.CreateTestcaseDirs() / "dumped_f32_model.onnx";
    std::ofstream stream(path, std::ios::binary);
    stream.write(model->model_data.data(), static_cast<std::streamsize>(model->model_data.size()));
    ASSERT_TRUE(stream.good()) << path;
  }
  ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model->model_data, "ScatterND_reduction_fallback",
                                                     options, ExpectedEPNodeAssignment::None));
}
}  // namespace

class QnnInteg_ScatterND_IntegrationTest : public QnnHTPBackendTests {};

TEST_F(QnnInteg_ScatterND_IntegrationTest, Int64DynamicMaxFallsBack) {
  AssertScatterNDFallback("max");
}

TEST_F(QnnInteg_ScatterND_IntegrationTest, Int64DynamicMinFallsBack) {
  AssertScatterNDFallback("min");
}

}  // namespace onnxruntime::test

#endif
