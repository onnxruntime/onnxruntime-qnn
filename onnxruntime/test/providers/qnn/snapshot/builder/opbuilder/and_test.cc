// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/and_graph_assertions.h"
#include "test/providers/qnn/infra/and_test_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_And_OpBuilderTest : public ::testing::TestWithParam<AndSpec> {};

TEST_P(QnnSnapshot_And_OpBuilderTest, Case) {
  // Canonical direct OpBuilder goldens use the Linux x86 HTP simulator.
  // Preserve the existing runtime skips; an additional target graph/golden
  // tuple needs separate qualification. Accuracy owns hardware numerics and
  // legacy helper skips, independently of these graph-only profile gates.
  QNN_SKIP_TEST_ON_WINDOWS("Direct OpBuilder snapshots require the Linux x86 HTP simulator");
  QNN_SKIP_TEST_ON_AARCH64("Direct OpBuilder snapshots require the Linux x86 HTP simulator");
  const AndSpec& spec = GetParam();
  const auto* builder = qnn::GetOpBuilder("And");
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  RegisterAndInitializers(spec, ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP simulator is not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, AndGraphInputNames(spec), {"Y"});
  ASSERT_NE(wrapper, nullptr);
  auto node = MakeAndNodeUnit(spec);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_NO_FATAL_FAILURE(AssertAndTensors(*wrapper, spec));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertAndGraph(wrapper->GetQnnJSONGraph().at("graph"), *wrapper));
  AssertSnapshotJson(*wrapper, spec.name);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_And_OpBuilderTest, ::testing::ValuesIn(kAndSpecs),
    [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
