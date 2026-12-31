// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/concat/concat_utils.h"

namespace onnxruntime::test {
namespace {

void RunConcatSnapshot(const ConcatSpec& spec, const QnnRealHtpBackendManagerContext& htp) {
  g_mock_init_reg.clear();
  std::vector<std::string> feed_names;
  std::vector<OrtNodeUnitIODef> inputs;
  const auto definitions = MakeConcatInputs(spec);
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    const auto name = "input_" + std::to_string(i);
    const auto& input = spec.inputs[i];
    if (input.initializer) {
      g_mock_init_reg.AddTensorFloat(name, input.shape, {});
    } else {
      feed_names.push_back(name);
    }
    if (spec.qdq) {
      const auto qp = GetTestInputQuantParams<uint8_t>(definitions[i]);
      inputs.push_back(MakeMockQDQIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, input.shape,
                                        g_mock_init_reg.AddScalarFloat(name + "_scale", qp.scale),
                                        g_mock_init_reg.AddScalarUint8(name + "_zp", qp.zero_point)));
    } else {
      inputs.push_back(MakeMockIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input.shape));
    }
  }
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
  if (spec.qdq) {
    const auto qp = ComputeConcatOutputQuantParams(MakeConcatInputData(spec));
    output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.output_shape,
                              g_mock_init_reg.AddScalarFloat("output_scale", qp.scale),
                              g_mock_init_reg.AddScalarUint8("output_zp", qp.zero_point));
  }

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, feed_names, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("axis", spec.axis)};
  auto node = spec.qdq ? MakeMockQDQNodeUnit("Concat", inputs, {output}, "Concat_node", "", spec.opset, 0, attrs)
                       : MakeMockNodeUnit("Concat", inputs, {output}, "Concat_node", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("Concat");
  ASSERT_NE(builder, nullptr);
  const auto status = [&] {
    if (g_mock_init_reg.vi_array.empty() || spec.qdq) {
      return builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
    }
    // Preserve the mock NodeUnit API while letting Concat query the initializer shape.
    OrtApi initializer_api = Ort::GetApi();
    initializer_api.GetValueInfoTypeInfo = ctx.stub_ort_api.GetValueInfoTypeInfo;
    initializer_api.CastTypeInfoToTensorInfo = ctx.stub_ort_api.CastTypeInfoToTensorInfo;
    initializer_api.GetDimensionsCount = ctx.stub_ort_api.GetDimensionsCount;
    initializer_api.GetDimensions = ctx.stub_ort_api.GetDimensions;
    OrtGlobalApiOverride api_override(&initializer_api);
    return builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  }();
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertConcatGraph(wrapper->GetQnnJSONGraph(), spec, false));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.golden_name, "snapshot/builder/opbuilder/concat_g07");
}

class QnnSnapshot_Concat_OpBuilderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!htp_.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  }

  QnnRealHtpBackendManagerContext htp_;
};

}  // namespace

TEST_F(QnnSnapshot_Concat_OpBuilderTest, EmptyDynamicFp32) {
  RunConcatSnapshot(kConcatEmptyDynamicFp32, htp_);
}

TEST_F(QnnSnapshot_Concat_OpBuilderTest, EmptyInitializerFp32) {
  RunConcatSnapshot(kConcatEmptyInitializerFp32, htp_);
}

TEST_F(QnnSnapshot_Concat_OpBuilderTest, QDQU8ThreeInputsLastAxis) {
  RunConcatSnapshot(kConcatQDQU8ThreeInputsLastAxis, htp_);
}

TEST_F(QnnSnapshot_Concat_OpBuilderTest, QDQU8TwoInputsSecondAxis) {
  RunConcatSnapshot(kConcatQDQU8TwoInputsSecondAxis, htp_);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
