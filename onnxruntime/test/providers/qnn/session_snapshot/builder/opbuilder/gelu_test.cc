// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "test/providers/qnn/infra/gelu_graph_assertions.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/infra/gelu_test_utils.h"

namespace onnxruntime {
namespace test {
using namespace gelu_test;

// Fusion and rejection belong to the node-group/session path. Negative graphs
// can have several partitions; the shared all-partition helper retains them.
class QnnSnapshot_Gelu_SessionTest : public QnnHTPBackendTests,
                                     public ::testing::WithParamInterface<GeluSpec> {};

TEST_P(QnnSnapshot_Gelu_SessionTest, Case) {
  const auto& spec = GetParam();
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto options = GeluProviderOptions();
#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  AssertSessionSnapshotJsons(
      GeluSessionModel(spec), options, GeluOpset(spec), spec.name, "", __FILE__,
      [&](const auto& graphs) { AssertGeluFusion(graphs, spec.fused, spec.shape); },
      [&](const Ort::Session& session) {
        EXPECT_EQ(session.GetOutputCount(), (spec.kind == GeluKind::TanhShared ||
                                             spec.kind == GeluKind::TanhSharedForward)
                                                ? 2u
                                                : 1u);
      });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Gelu_SessionTest, ::testing::ValuesIn(GeluSpecs(GeluScenarioGroup::Fusion)),
    [](const ::testing::TestParamInfo<GeluSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
