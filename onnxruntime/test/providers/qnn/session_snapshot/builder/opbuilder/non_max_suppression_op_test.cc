// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/non_max_suppression_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/non_max_suppression_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<NmsRuntimeSpec> MakeNonMaxSuppressionSessionSnapshotSpecs() {
  std::vector<NmsRuntimeSpec> result;
  for (const auto& spec : kNmsRuntimeSpecs) {
    if (spec.profile != NmsProfile::Float) result.push_back(spec);
  }
  return result;
}

}  // namespace

class QnnSnapshot_NonMaxSuppression_SessionTest
    : public QnnHTPBackendTests,
      public ::testing::WithParamInterface<NmsRuntimeSpec> {};

TEST_P(QnnSnapshot_NonMaxSuppression_SessionTest, Case) {
  const auto& spec = GetParam();
  const ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Graph-only checks deliberately do not inherit ARM64 inference-only skips.
  // Existing session goldens keep their original keys; paired runtime IDs use legacy stems.
  const auto* golden_name = spec.profile == NmsProfile::Uint8 ? "QDQ_Uint8" : "QDQ_Uint16";
  AssertSessionSnapshotJson(BuildNonMaxSuppressionModel(spec.profile), options, 11, golden_name,
                            "session_snapshot/builder/opbuilder/non_max_suppression",
                            [&](const nlohmann::json& graph) {
                              AssertNonMaxSuppressionGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}, true, spec.profile);
                            });
}

INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_NonMaxSuppression_SessionTest, ::testing::ValuesIn(MakeNonMaxSuppressionSessionSnapshotSpecs()),
                         [](const ::testing::TestParamInfo<NmsRuntimeSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
