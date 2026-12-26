// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/mock_init_registry.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/scatternd/scatternd_utils.h"

namespace onnxruntime::test {

namespace {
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
