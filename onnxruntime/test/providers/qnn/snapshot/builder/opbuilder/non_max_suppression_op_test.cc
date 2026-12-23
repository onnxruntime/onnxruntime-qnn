// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/nonmaxsuppression_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/nonmaxsuppression_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<NmsRuntimeSpec> GetNmsSnapshotSpecs() {
  std::vector<NmsRuntimeSpec> result;
  for (const auto& spec : kNmsRuntimeSpecs) {
    if (spec.profile == NmsProfile::Float) result.push_back(spec);
  }
  return result;
}

void RunNmsSnapshot(const NmsRuntimeSpec& spec) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddScalarInt64("max_output_boxes", 2);
  g_mock_init_reg.AddScalarFloat("iou_threshold", 0.5f);
  g_mock_init_reg.AddScalarFloat("score_threshold", 0.0f);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"boxes", "scores"}, {"selected_indices"});
  ASSERT_NE(wrapper, nullptr);
  std::vector<OrtNodeUnitIODef> inputs{
      MakeMockIODef("boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 4, 4}),
      MakeMockIODef("scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1, 4}),
      MakeMockIODef("max_output_boxes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{}),
      MakeMockIODef("iou_threshold", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}),
      MakeMockIODef("score_threshold", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{})};
  auto output = MakeMockIODef("selected_indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2, 3});
  auto unit = MakeMockNodeUnit("NonMaxSuppression", inputs, {output}, "nms_node", "", 11, 0,
                               {FakeOpAttr::MakeInt64("center_point_box", 0)});
  const auto* builder = qnn::GetOpBuilder("NonMaxSuppression");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE(AssertNmsGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}));
  const auto& nodes = graph.at("graph").at("nodes");
  ASSERT_EQ(nodes.size(), 2u);
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_NON_MAX_SUPPRESSION) {
      EXPECT_EQ(node.at("input_names"), nlohmann::json::array({"boxes", "scores"}));
    }
  }
  const auto& tensors = graph.at("graph").at("tensors");
  for (const auto* name : {"boxes", "scores"}) {
    EXPECT_EQ(tensors.at(name).at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  }
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/non_max_suppression");
}

}  // namespace

class QnnSnapshot_NonMaxSuppression_OpBuilderTest : public ::testing::TestWithParam<NmsRuntimeSpec> {};
TEST_P(QnnSnapshot_NonMaxSuppression_OpBuilderTest, Case) { RunNmsSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_NonMaxSuppression_OpBuilderTest, ::testing::ValuesIn(GetNmsSnapshotSpecs()),
    [](const ::testing::TestParamInfo<NmsRuntimeSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
