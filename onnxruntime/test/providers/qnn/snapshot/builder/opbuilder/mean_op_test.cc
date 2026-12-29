// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_Mean_OpBuilderTest : public ::testing::TestWithParam<MeanSpec> {};

TEST_P(QnnSnapshot_Mean_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  ASSERT_FALSE(spec.qdq);
  g_mock_init_reg.clear();
  OpBuilderTestContext context;
  SetupMockInitRegistryStubs(context);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "libQnnHtp.so not available";
  std::vector<std::string> names;
  std::vector<OrtNodeUnitIODef> inputs;
  for (size_t index = 0; index < spec.inputs.size(); ++index) {
    names.push_back("input" + std::to_string(index));
    inputs.push_back(MakeMockIODef(names.back(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.inputs[index].shape));
  }
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, names, {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto node = MakeMockNodeUnit("Mean", inputs,
                               {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape)},
                               "mean", "", spec.opset);
  const auto* builder = qnn::GetOpBuilder("Mean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertMeanGraph(wrapper->GetQnnJSONGraph(), spec));
  ASSERT_FALSE(::testing::Test::HasFailure());
  // Preserve the existing path/basename while reducing the graph tier.
  AssertSnapshotJson(*wrapper, spec.name, "session_snapshot/builder/opbuilder/mean");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Mean_OpBuilderTest, ::testing::ValuesIn(kMeanOpBuilderSpecs),
    [](const ::testing::TestParamInfo<MeanSpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test
#endif
