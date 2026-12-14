// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/test_support/builder/opbuilder/inverse/inverse_graph_assertions.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/inverse/inverse_specs.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_Inverse_OpBuilderTest : public ::testing::TestWithParam<InverseSpec> {};

TEST_P(QnnSnapshot_Inverse_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"X"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  auto node = MakeMockNodeUnit("Inverse", {MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape)},
                               {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape)},
                               "Inverse_node", "com.microsoft", 1);
  const auto* builder = qnn::GetOpBuilder("Inverse");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  // Direct translation has no numerical feeds. The mixed-determinant ID
  // asserts two independent rows and determinant broadcasting here; its
  // paired Accuracy owns the literal input and inverse-value oracle.
  ASSERT_NO_FATAL_FAILURE(AssertInverseFloatGraph(wrapper->GetQnnJSONGraph(), spec.shape, "X", "Y"));
  AssertSnapshotJson(*wrapper, spec.name);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Inverse_OpBuilderTest,
    ::testing::ValuesIn([] {
      auto specs = kInverseCpuShapeSpecs;
      specs.insert(specs.end(), kInverseFp32Specs.begin(), kInverseFp32Specs.end());
      specs.insert(specs.end(), kInverseEnhancementSpecs.begin(), kInverseEnhancementSpecs.end());
      return specs;
    }()),
    [](const ::testing::TestParamInfo<InverseSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
