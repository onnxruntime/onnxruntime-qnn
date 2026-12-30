// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include "test/providers/qnn/test_support/builder/opbuilder/gemm/gemm_utils.h"

namespace onnxruntime::test {

class QnnInteg_Gemm_Integration_HTPTest : public QnnHTPBackendTests {};

TEST_F(QnnInteg_Gemm_Integration_HTPTest, GemmLPBQ_U16ActivationU8Output_FallsBackToCpu) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto options = MakeGemmProviderOptions(kLpbqMixedFallback);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  TryEnableQNNSaver(options);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildGemmQDQBlockModel(kLpbqMixedFallback), 21);
  VerifyQnnEpModelAssignment(model->model_data, "gemm_lpbq_mixed_fallback", options,
                             ExpectedEPNodeAssignment::None);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))
