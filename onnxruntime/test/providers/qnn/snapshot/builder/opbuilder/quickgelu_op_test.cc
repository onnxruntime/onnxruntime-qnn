// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
#include <filesystem>
#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/quickgelu/swish_utils.h"

namespace onnxruntime::test {
namespace {
template <typename QType>
inline QuantParams<QType> MakeSwishOutputQuantParams(const SwishSpec& spec) {
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  OrtGlobalApiOverride real_api{OrtGetApiBase()->GetApi(ORT_API_VERSION)};
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildSwishFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "Swish_reference", model->builder.feeds_, outputs);
  if (outputs.size() != 1) throw std::runtime_error("Swish expected one CPU reference output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  return GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}
template <typename QType>
inline MockNodeUnit MakeSwishQDQNodeUnit(const SwishSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeSwishInput(spec));
  const auto output = MakeSwishOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Swish", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Swish_node", spec.domain, spec.opset, 0, std::move(attrs));
}
inline MockNodeUnit MakeSwishTypedNodeUnit(const SwishSpec& spec) {
  g_mock_init_reg.clear();
  const auto dtype = std::string(spec.mode) == "Fp16" ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<FakeOpAttr> attrs;
  return MakeMockNodeUnit("Swish", {MakeMockIODef("data", dtype, spec.shape)}, {MakeMockIODef("output", dtype, spec.shape)},
                          "Swish_node", spec.domain, spec.opset, 0, std::move(attrs));
}

void RunSwishFp16Snapshot(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeSwishTypedNodeUnit(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Swish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSwishGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunSwishQDQU16Snapshot(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeSwishQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Swish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSwishGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunSwishQDQU8Snapshot(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeSwishQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Swish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSwishGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
}  // namespace
class QnnSnapshot_Swish_OpBuilder_G04Test : public QnnHTPBackendTests {};
TEST_F(QnnSnapshot_Swish_OpBuilder_G04Test, UnaryOp_Swish_FP16) {
  RunSwishFp16Snapshot(GetSwishSpec("UnaryOp_Swish_FP16"));
}
TEST_F(QnnSnapshot_Swish_OpBuilder_G04Test, UnaryOp_Swish_QDQ_U8) {
  RunSwishQDQU8Snapshot(GetSwishSpec("UnaryOp_Swish_QDQ_U8"));
}
TEST_F(QnnSnapshot_Swish_OpBuilder_G04Test, UnaryOp_Swish_QDQ_U16) {
  RunSwishQDQU16Snapshot(GetSwishSpec("UnaryOp_Swish_QDQ_U16"));
}
TEST_F(QnnSnapshot_Swish_OpBuilder_G04Test, UnaryOp_Swish_QnnGraph) {
  RunSwishQDQU8Snapshot(GetSwishSpec("UnaryOp_Swish_QnnGraph"));
}
}  // namespace onnxruntime::test
#endif
