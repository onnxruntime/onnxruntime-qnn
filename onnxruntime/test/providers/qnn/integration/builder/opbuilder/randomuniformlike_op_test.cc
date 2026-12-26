// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime::test {

namespace {
GetTestModelFn BuildRandomUniformLikeAddModel() {
  return [](ModelTestBuilder& builder) {
    const std::vector<float> data{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    builder.MakeInput<float>("input", {1, 4, 3}, data);
    builder.AddNode("RandomUniformLike", "RandomUniformLike", {"input"}, {"random_out"}, kOnnxDomain,
                    {MakeAttribute("low", 0.0f), MakeAttribute("high", 10.0f), MakeAttribute("seed", 42.0f)});
    builder.MakeOutput("Y");
    builder.AddNode("Add", "Add", {"input", "random_out"}, {"Y"});
  };
}
}  // namespace

class QnnInteg_RandomUniformLike_IntegrationTest : public QnnHTPBackendTests {};

TEST_F(QnnInteg_RandomUniformLike_IntegrationTest, SeededRandomFeedsAdd) {
  const auto assignment = CreateEPNodeAssignmentVerifier("QNNExecutionProvider", {"RandomUniformLike", "Add"});
  // This helper still runs the QNN graph; it only skips the CPU session and value comparison.
  ASSERT_NO_FATAL_FAILURE(RunQnnModelTest(
      BuildRandomUniformLikeAddModel(), {{"backend_type", "htp"}}, 14,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{}, &assignment},
      OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, /*verify_outputs=*/false));
}

}  // namespace onnxruntime::test

#endif
