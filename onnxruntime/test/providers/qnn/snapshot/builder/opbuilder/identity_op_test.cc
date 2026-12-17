// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/identity/identity_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_Identity_OpBuilderTest : public ::testing::TestWithParam<IdentitySpec> {};

TEST_P(QnnSnapshot_Identity_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeIdentityNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Identity");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertIdentityTransposeGraph(wrapper->GetQnnJSONGraph(), spec, "data", "output");
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/identity");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Identity_OpBuilderTest,
    ::testing::Values(kIdentitySpecs[1], kIdentitySpecs[2], kIdentitySpecs[3]),
    [](const ::testing::TestParamInfo<IdentitySpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif
