// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/randomnormallike/randomnormallike_utils.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_RandomNormalLike_SessionTest : public QnnHTPBackendTests,
                                                 public ::testing::WithParamInterface<RandomNormalLikeSpec> {};

// Only QDQ scenarios need an ORT session: constructing a mock QDQ NodeUnit
// would assume the selector's result for optional input DQ, signed/mixed Q,
// observable float outputs and multiple consumers. Float-only generator/Cast/
// Add contracts use the cheaper OpBuilder Snapshot tier instead.
TEST_P(QnnSnapshot_RandomNormalLike_SessionTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}};
  // Match the broad RunQnnModelTest default even for fixed-point scenarios.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  auto build = [&spec](ModelTestBuilder& builder) { BuildRandomNormalLikeModel(builder, spec); };
  auto check = [&spec](const nlohmann::json& graph) { AssertRandomNormalLikeGraph(graph, spec); };
  AssertSessionSnapshotJson(build, options, GetRandomNormalLikeOpset(spec), spec.name,
                            "session_snapshot/builder/opbuilder/randomnormallike", check);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_RandomNormalLike_SessionTest, ::testing::ValuesIn(kRandomNormalLikeQDQSpecs),
    [](const ::testing::TestParamInfo<RandomNormalLikeSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
