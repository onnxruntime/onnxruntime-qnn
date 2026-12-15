// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <string>

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_specs.h"

namespace onnxruntime {
namespace test {
namespace {

void RunNonZeroSessionSnapshot(const NonZeroSpec& spec) {
  auto options = NonZeroHtpProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  AssertSessionSnapshotJson(BuildNonZeroModelFn(spec), options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/nonzero", check);
}

}  // namespace

class QnnSnapshot_NonZero_SessionTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<NonZeroSpec> {};

TEST_P(QnnSnapshot_NonZero_SessionTest, Case) {
  RunNonZeroSessionSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_NonZero_SessionTest, ::testing::ValuesIn(GetNonZeroParitySpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_NonZero_Session_EnhancementTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_NonZero_Session_EnhancementTest, NonZero_NegativeAndSignedZero) {
  RunNonZeroSessionSnapshot(GetNonZeroSignedZeroSpec());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build on legacy HTP platforms
