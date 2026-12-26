// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/mock_init_registry.h"
#include "test/providers/qnn/infra/mock_node_unit.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/scatternd/scatternd_utils.h"

namespace onnxruntime::test {

namespace {
MockNodeUnit MakeScatterNDNode(const ScatterNDSpec& spec) {
  std::vector<FakeOpAttr> attributes;
  if (spec.reduction) {
    attributes.push_back(FakeOpAttr::MakeString("reduction", spec.reduction));
  }
  constexpr auto type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  return MakeMockNodeUnit("ScatterND",
                          {MakeMockIODef("input_defs_1_0", type, std::vector<int64_t>{4}),
                           MakeMockIODef("input_defs_1_1", type, std::vector<int64_t>{1, 1}),
                           MakeMockIODef("input_defs_1_2", type, std::vector<int64_t>{1})},
                          {MakeMockIODef("Y", type, std::vector<int64_t>{4})},
                          "ScatterND_node", "", kScatterNDOpset, 0, std::move(attributes));
}

void AssertScatterNDSnapshot(const ScatterNDSpec& spec) {
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeScatterNDNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input_defs_1_0", "input_defs_1_1", "input_defs_1_2"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("ScatterND");
  ASSERT_NE(builder, nullptr);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertScatterNDGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/scatternd");
}
}  // namespace

class QnnSnapshot_ScatterND_OpBuilderTest : public ::testing::Test {};

TEST_F(QnnSnapshot_ScatterND_OpBuilderTest, Int64DynamicNone) {
  AssertScatterNDSnapshot(kScatterNDSpecs[0]);
}

TEST_F(QnnSnapshot_ScatterND_OpBuilderTest, Int64DynamicAdd) {
  AssertScatterNDSnapshot(kScatterNDSpecs[1]);
}

TEST_F(QnnSnapshot_ScatterND_OpBuilderTest, Int64DynamicMul) {
  AssertScatterNDSnapshot(kScatterNDSpecs[2]);
}

}  // namespace onnxruntime::test

#endif
