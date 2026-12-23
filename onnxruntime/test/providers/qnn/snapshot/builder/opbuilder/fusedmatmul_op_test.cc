// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"

#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_builder_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_FusedMatMul_OpBuilderTest : public ::testing::TestWithParam<FusedMatMulSpec> {};

TEST_P(QnnSnapshot_FusedMatMul_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) {
    GTEST_SKIP() << "QNN HTP backend unavailable";
  }

  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {kFusedMatMulInputA, kFusedMatMulInputB}, {kFusedMatMulOutput});
  ASSERT_NE(wrapper, nullptr);
  ASSERT_NO_FATAL_FAILURE(BuildFusedMatMulBuilderModel(*wrapper, ctx, spec));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulGraph(wrapper->GetQnnJSONGraph(), spec));
  ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulAlphaConstant(*wrapper, spec));
  AssertSnapshotJson(*wrapper, spec.name);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_FusedMatMul_OpBuilderTest, ::testing::ValuesIn(kFusedMatMulFloatSpecs),
    [](const ::testing::TestParamInfo<FusedMatMulSpec>& info) { return info.param.name; });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
