// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_specs.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_graph_assertions.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_LeakyRelu_OpBuilderTest : public ::testing::TestWithParam<LeakyReluSpec> {};

TEST_P(QnnSnapshot_LeakyRelu_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeLeakyReluNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("LeakyRelu");
  ASSERT_NE(builder, nullptr);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));

  AssertLeakyReluGraph(wrapper->GetQnnJSONGraph(), spec);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/leakyrelu");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_LeakyRelu_OpBuilderTest, ::testing::ValuesIn(kLeakyReluSpecs),
    [](const ::testing::TestParamInfo<LeakyReluSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif
