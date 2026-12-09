// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {
// Mean is not registered as a QDQ node group: keep the actual session's Q/DQ and
// float Add/Divide lowering rather than manufacturing a quantized Mean mock.
class QnnSnapshot_Mean_SessionTest : public QnnHTPBackendTests,
                                     public ::testing::WithParamInterface<MeanSpec> {};

TEST_P(QnnSnapshot_Mean_SessionTest, Case) {
  const auto& spec = GetParam();
  auto options = MeanProviderOptions(spec);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  // Preserve existing golden identity when aligning the source filename.
  AssertSessionSnapshotJson(
      BuildMeanSessionModel(spec), options, spec.opset, spec.name,
      "session_snapshot/builder/opbuilder/mean", __FILE__,
      [&spec](const nlohmann::json& graph) { CheckMeanGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Mean_SessionTest, ::testing::ValuesIn(kMeanSpecs),
    [](const ::testing::TestParamInfo<MeanSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
