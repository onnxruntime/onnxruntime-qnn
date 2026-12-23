// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/randomnormallike/randomnormallike_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Direct translation suffices for these float-only contracts. Accuracy retains
// the legacy literal feeds, full-session assignment and inference; this tier
// composes the generator/Cast/Add graph without an ORT session or execution.
void BuildRandomNormalLikeFloatModel(OpBuilderTestContext& ctx, qnn::QnnModelWrapper& wrapper,
                                     const RandomNormalLikeSpec& spec) {
  ASSERT_EQ(spec.input_quant, RandomNormalLikeQuantType::None);
  ASSERT_EQ(spec.output_quant, RandomNormalLikeQuantType::None);
  const auto input_dtype = spec.input_fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const auto output_dtype = spec.output_fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const auto input = MakeMockIODef("input", input_dtype, spec.shape);
  const auto random_output = MakeMockIODef("random_out", output_dtype, spec.shape);
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeFloat("mean", spec.mean), FakeOpAttr::MakeFloat("scale", spec.scale)};
  if (spec.has_seed) attrs.push_back(FakeOpAttr::MakeFloat("seed", 42.0f));
  if (spec.explicit_dtype) attrs.push_back(FakeOpAttr::MakeInt64("dtype", output_dtype));
  {
    auto node = MakeMockNodeUnit("RandomNormalLike", {input}, {random_output}, "RandomNormalLike", "", 14, 0, attrs);
    ASSERT_EQ(node.Get().Inputs().size(), 1u);
    EXPECT_EQ(node.Get().Inputs()[0].type, input_dtype);
    EXPECT_EQ(node.Get().Inputs()[0].shape, spec.shape);
    const auto* builder = qnn::GetOpBuilder("RandomNormalLike");
    ASSERT_NE(builder, nullptr);
    const auto status = builder->AddToModelBuilder(wrapper, node, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  // MockNodeUnit holds a global API override. Destroy the generator holder
  // before creating Add's holder so each builder sees its own fake graph API.
  {
    const std::string add_input_name = spec.input_fp16 != spec.output_fp16 ? "add_input" : "input";
    const auto add_input = MakeMockIODef(add_input_name, output_dtype, spec.shape);
    const auto output = MakeMockIODef("Y", output_dtype, spec.shape);
    auto node = MakeMockNodeUnit("Add", {add_input, random_output}, {output}, "Add", "", 14, 1);
    const auto* builder = qnn::GetOpBuilder("Add");
    ASSERT_NE(builder, nullptr);
    const auto status = builder->AddToModelBuilder(wrapper, node, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
}

}  // namespace

class QnnSnapshot_RandomNormalLike_OpBuilderTest : public QnnHTPBackendTests,
                                                   public ::testing::WithParamInterface<RandomNormalLikeSpec> {};

TEST_P(QnnSnapshot_RandomNormalLike_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend is unavailable";
  std::vector<std::string> inputs{"input"};
  if (spec.input_fp16 != spec.output_fp16) inputs.push_back("add_input");
  std::vector<std::string> outputs{"Y"};
  if (spec.output_use == RandomNormalLikeOutputUse::GraphOutput) outputs.push_back("random_out");
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, inputs, outputs);
  ASSERT_NE(wrapper, nullptr);
  ASSERT_NO_FATAL_FAILURE(BuildRandomNormalLikeFloatModel(ctx, *wrapper, spec));
  if (::testing::Test::HasFailure()) return;
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertRandomNormalLikeGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/randomnormallike");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_RandomNormalLike_OpBuilderTest, ::testing::ValuesIn(kRandomNormalLikeFloatSpecs),
    [](const ::testing::TestParamInfo<RandomNormalLikeSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
