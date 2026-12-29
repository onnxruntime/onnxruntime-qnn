// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reciprocal/reciprocal_utils.h"

namespace onnxruntime {
namespace test {
class QnnSnapshot_Reciprocal_SessionTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<ReciprocalSpec> {};

TEST_P(QnnSnapshot_Reciprocal_SessionTest, Case) {
  const auto& spec = GetParam();
  auto options = MakeReciprocalProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  const auto f32 = BuildReciprocalFp32Model(spec);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  const auto model = BuildQDQModelWithReferenceOutputs<uint8_t>(f32, BuildReciprocalQDQModel<uint8_t>(spec), spec.opset, "arithmetic_snapshot_f32");
  AssertSessionSnapshotJson(model, options, spec.opset, spec.name, "", [&spec](const nlohmann::json& graph) { AssertReciprocalGraph(graph, spec); }, __FILE__);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Reciprocal_SessionTest, ::testing::Values(kReciprocalSpecs[2]),
    [](const ::testing::TestParamInfo<ReciprocalSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
