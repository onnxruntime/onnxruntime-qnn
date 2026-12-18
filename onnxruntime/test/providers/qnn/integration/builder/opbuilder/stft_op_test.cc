// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <string>

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_utils.h"

namespace onnxruntime {
namespace test {

class QnnInteg_Stft_FallbackTest : public QnnHTPBackendTests,
                                   public ::testing::WithParamInterface<StftSpec> {};

TEST_P(QnnInteg_Stft_FallbackTest, Case) {
  const auto& spec = GetParam();
  ASSERT_TRUE(spec.FallsBack());
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  // Preserve the original broad FP16/FP32 helper skip and compile profiles.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto build = [&spec](ModelTestBuilder& builder) { BuildStftModel(builder, spec); };
  // Component owns scalar rejection. This public-session contract verifies
  // None assignment and successful CPU execution when QNN declines STFT.
  RunQnnModelTest(build, options, 17,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-3f)});
}

INSTANTIATE_TEST_SUITE_P(
    , QnnInteg_Stft_FallbackTest, ::testing::ValuesIn(GetStftFallbackSpecs()),
    [](const ::testing::TestParamInfo<StftSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // Preserve the migrated legacy fallback's non-minimal/platform gates.
