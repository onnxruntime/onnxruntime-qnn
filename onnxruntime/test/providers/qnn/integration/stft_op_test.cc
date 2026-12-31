// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<StftSpec> MakeStftFallbackSpecs() {
  std::vector<StftSpec> specs;
  for (const auto& spec : GetStftSpecs()) {
    if (spec.IsStftFallback()) specs.push_back(spec);
  }
  return specs;
}

}  // namespace

class QnnInteg_Stft_Integration_FallbackTest : public QnnHTPBackendTests,
                                               public ::testing::WithParamInterface<StftSpec> {};

TEST_P(QnnInteg_Stft_Integration_FallbackTest, Case) {
  const auto& spec = GetParam();
  ASSERT_TRUE(spec.IsStftFallback());
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  // Preserve the original FP16/FP32 helper skip.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto build = [&spec](ModelTestBuilder& builder) { BuildStftModel(builder, spec); };
  // Component owns scalar rejection. This public-session contract verifies
  // None assignment and successful CPU execution when QNN declines STFT.
  RunQnnModelTest(build, options, 17,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-3f)});
}

INSTANTIATE_TEST_SUITE_P(
    , QnnInteg_Stft_Integration_FallbackTest, ::testing::ValuesIn(MakeStftFallbackSpecs()),
    [](const ::testing::TestParamInfo<StftSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))
