// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/reduce_test_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/reduce_graph_assertions.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

void RegisterAxes(const ReduceL2Spec& s) {
  if (s.opset < 18) return;
  MockInitSpec axes;
  axes.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  axes.dims = {static_cast<int64_t>(s.axes.size())};
  axes.raw_bytes.resize(s.axes.size() * sizeof(int64_t));
  std::memcpy(axes.raw_bytes.data(), s.axes.data(), axes.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(axes));
}

std::vector<FakeOpAttr> ReduceAttributes(const ReduceL2Spec& s) {
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", s.keepdims ? 1 : 0)};
  if (s.opset < 18)
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", s.axes));
  else
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  return attrs;
}

template <typename QType>
void RunReduceQDQSnapshot(const ReduceL2Spec& s) {
  // CPU inference must finish before MockNodeUnit overrides the global OrtApi.
  const auto output_params = GetReduceL2OutputQuantParams<QType>(s);
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceL2InputDef(s));
  g_mock_init_reg.clear();
  RegisterAxes(s);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params[0].scale);
  const auto add_zp = [](const char* name, QType value) {
    if constexpr (std::is_same_v<QType, uint16_t>)
      return g_mock_init_reg.AddScalarUint16(name, value);
    else if constexpr (std::is_same_v<QType, int8_t>)
      return g_mock_init_reg.AddScalarInt8(name, value);
    else
      return g_mock_init_reg.AddScalarUint8(name, value);
  };
  const auto* input_zp = add_zp("input_zero_point", input_params.zero_point);
  const auto* output_zp = add_zp("output_zero_point", output_params[0].zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", s.qdq_dtype, s.input_shape, input_scale, input_zp)};
  if (s.opset >= 18) inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                    std::vector<int64_t>{static_cast<int64_t>(s.axes.size())}));
  auto output = MakeMockQDQIODef("output", s.qdq_dtype, ReduceL2OutputShape(s), output_scale, output_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceL2", inputs, {output}, "reduce", "", s.opset, 0, ReduceAttributes(s));
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertReduceL2Graph(wrapper->GetQnnJSONGraph(), s, input_params.scale, input_params.zero_point,
                      output_params[0].scale, output_params[0].zero_point);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  AssertSnapshotJson(*wrapper, s.name);
}

}  // namespace

class QnnSnapshot_ReduceL2_OpBuilder_FloatTest : public ::testing::TestWithParam<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_OpBuilder_FloatTest, Case) {
  const auto& s = GetParam();
  g_mock_init_reg.clear();
  RegisterAxes(s);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  std::vector<OrtNodeUnitIODef> inputs{MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, s.input_shape)};
  if (s.opset >= 18) inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                    std::vector<int64_t>{static_cast<int64_t>(s.axes.size())}));
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ReduceL2OutputShape(s));
  auto unit = MakeMockNodeUnit("ReduceL2", inputs, {output}, "reduce", "", s.opset, 0, ReduceAttributes(s));
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertReduceL2Graph(wrapper->GetQnnJSONGraph(), s);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  AssertSnapshotJson(*wrapper, s.name);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceL2_OpBuilder_FloatTest, ::testing::ValuesIn(kReduceL2FloatSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceL2_OpBuilder_QDQTest : public ::testing::TestWithParam<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_OpBuilder_QDQTest, Case) {
  const auto& s = GetParam();
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceQDQSnapshot<uint8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceQDQSnapshot<int8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceQDQSnapshot<uint16_t>(s);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceL2_OpBuilder_QDQTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
