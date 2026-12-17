// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/nonmaxsuppression_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Scenario construction stays local to the session tier. It reproduces the
// legacy HTP graph, including input Q/DQ, static output and no output Q.
GetTestModelFn BuildNmsSessionModel(NmsProfile profile) {
  return [profile](ModelTestBuilder& builder) {
    builder.MakeInput<float>("boxes", {1, 4, 4}, kNmsHtpBoxes);
    builder.MakeInput<float>("scores", {1, 1, 4}, kNmsHtpScores);
    std::string boxes = "boxes";
    std::string scores = "scores";
    if (profile == NmsProfile::Uint8) {
      boxes = AddQDQNodePair<uint8_t>(builder, "qdq_boxes", boxes, kNmsBoxesScale, 0);
      scores = AddQDQNodePair<uint8_t>(builder, "qdq_scores", scores, kNmsScoresScale, 0);
    } else if (profile == NmsProfile::Uint16) {
      boxes = AddQDQNodePair<uint16_t>(builder, "qdq_boxes", boxes, kNmsBoxesScale, 0, true);
      scores = AddQDQNodePair<uint16_t>(builder, "qdq_scores", scores, kNmsScoresScale, 0, true);
    }
    builder.MakeInitializer<int64_t>("max_output_boxes", {}, {2});
    builder.MakeInitializer<float>("iou_threshold", {}, {0.5f});
    builder.MakeInitializer<float>("score_threshold", {}, {0.0f});
    builder.AddNode("nms_node", "NonMaxSuppression",
                    {boxes, scores, "max_output_boxes", "iou_threshold", "score_threshold"},
                    {"selected_indices"}, kOnnxDomain,
                    {MakeAttribute("center_point_box", int64_t{0})});
    builder.MakeOutput<int64_t>("selected_indices", std::vector<int64_t>{2, 3});
  };
}

}  // namespace

class QnnSnapshot_NonMaxSuppression_SessionTest
    : public QnnHTPBackendTests,
      public ::testing::WithParamInterface<NmsRuntimeSpec> {};

TEST_P(QnnSnapshot_NonMaxSuppression_SessionTest, Case) {
  const auto& spec = GetParam();
  const ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Graph-only checks deliberately do not inherit ARM64 inference-only skips.
  AssertSessionSnapshotJson(BuildNmsSessionModel(spec.profile), options, 11, spec.name,
                            "session_snapshot/builder/opbuilder/non_max_suppression",
                            [&](const nlohmann::json& graph) {
                              AssertNmsGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}, true, spec.profile);
                            });
}

INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_NonMaxSuppression_SessionTest, ::testing::ValuesIn(kNmsRuntimeSpecs),
                         [](const ::testing::TestParamInfo<NmsRuntimeSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
