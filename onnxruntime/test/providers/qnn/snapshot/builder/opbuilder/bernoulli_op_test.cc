// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_Bernoulli_OpBuilderTest : public QnnHTPBackendTests,
                                            public ::testing::WithParamInterface<BernoulliSpec> {};

TEST_P(QnnSnapshot_Bernoulli_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend is unavailable for the Op-builder Snapshot";
  OpBuilderTestContext ctx;
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"prob"}, {"out"});
  ASSERT_NE(wrapper, nullptr);
  auto node = MakeBernoulliNode(spec);
  const auto* builder = qnn::GetOpBuilder("Bernoulli");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertBernoulliHtpGraph(wrapper->GetQnnJSONGraph(), spec);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/bernoulli");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Bernoulli_OpBuilderTest, ::testing::Values(kBernoulliFloat32Spec, kBernoulliInt32OutputSpec),
    [](const ::testing::TestParamInfo<BernoulliSpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
