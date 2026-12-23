// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/tan/tan_utils.h"

namespace onnxruntime::test {

TEST(QnnSnapshot_Tan_OpBuilderTest, Fp32) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input_defs_1_0"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const std::vector<int64_t> shape(kTanShape.begin(), kTanShape.end());
  const auto node = MakeMockNodeUnit("Tan", {MakeMockIODef("input_defs_1_0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape)},
                                     {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape)},
                                     "Tan_node", "", 7);
  const auto* builder = qnn::GetOpBuilder("Tan");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertTanGraph(wrapper->GetQnnJSONGraph(), true));
  AssertSnapshotJson(*wrapper, "Fp32");
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
