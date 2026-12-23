// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "gtest/gtest.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {

namespace {

// CPU reference/calibration finishes before the mock OrtApi is installed.
template <typename QType>
void CalibrateReduceSnapshot(const GetTestModelFn& build, int opset,
                             QuantParams<QType>& params, std::vector<float>* input_values = nullptr) {
  ModelTestBuilder reference;
  build(reference);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset}, {kMSDomain, 1}}) {
    auto* entry = reference.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  reference.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string serialized;
  ASSERT_TRUE(reference.model_.SerializeToString(&serialized));
  std::vector<Ort::Value> outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(serialized, "reduce_snapshot_reference", reference.feeds_, outputs));
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  params = GetDataQuantParams<QType>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  if (input_values) {
    const auto& feed = reference.feeds_.at("input");
    const auto* data = feed.GetTensorData<float>();
    input_values->assign(data, data + feed.GetTensorTypeAndShapeInfo().GetElementCount());
  }
}

template <typename QType>
const OrtValueInfo* RegisterReduceZeroPoint(const char* name, QType value) {
  if constexpr (std::is_same_v<QType, int8_t>)
    return g_mock_init_reg.AddScalarInt8(name, value);
  else
    return g_mock_init_reg.AddScalarUint8(name, value);
}

std::vector<ReduceMinSpec> GetReduceMinSnapshotSpecs() {
  std::vector<ReduceMinSpec> result;
  for (const auto& spec : kReduceMinHtpSpecs) {
    if (std::string(spec.name) != "ReduceMinU8Opset18") result.push_back(spec);
  }
  return result;
}

template <typename QType>
void RunReduceMinQDQSnapshot(const ReduceMinSpec& spec) {
  const auto input = MakeReduceMinInput<TestInputDef<float>>(spec);
  const auto input_params = GetTestInputQuantParams<QType>(input);
  QuantParams<QType> output_params{};
  std::vector<float> input_values;
  ASSERT_NO_FATAL_FAILURE(CalibrateReduceSnapshot<QType>(BuildReduceMinFp32Model(spec, input), spec.opset,
                                                         output_params, &input_values));
  ASSERT_FALSE(input_values.empty());
  const float minimum = *std::min_element(input_values.begin(), input_values.end());
  const auto expected = QuantParams<QType>::Compute(minimum, minimum);
  EXPECT_FLOAT_EQ(output_params.scale, expected.scale);
  EXPECT_EQ(output_params.zero_point, expected.zero_point);
  g_mock_init_reg.clear();
  if (spec.opset >= 18) g_mock_init_reg.AddTensorInt64("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
  const auto* in_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* out_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
  const auto* in_zp = RegisterReduceZeroPoint("input_zp", input_params.zero_point);
  const auto* out_zp = RegisterReduceZeroPoint("output_zp", output_params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QType, int8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", dtype, spec.input_shape, in_scale, in_zp)};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims ? 1 : 0)};
  if (spec.opset >= 18) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, out_scale, out_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceMin", inputs, {output}, "reduce", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  ASSERT_EQ(graph.at("nodes").size(), 1u);
  ASSERT_NO_FATAL_FAILURE(AssertReduceMinNode(graph.at("nodes").begin().value(), "input", "output", spec.axes, spec.keepdims));
  const auto& tensors = graph.at("tensors");
  constexpr auto qnn_dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, qnn_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, qnn_dtype));
  for (const auto* name : {"input", "output"}) {
    const auto& params = std::string(name) == "input" ? input_params : output_params;
    const auto& quant = tensors.at(name).at("quant_params");
    EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").template get<float>(), params.scale);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
  }
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reducemin");
}

void RunReduceMinSnapshot(const ReduceMinSpec& spec) {
  if (spec.profile == ReduceMinProfile::QdqS8)
    RunReduceMinQDQSnapshot<int8_t>(spec);
  else
    RunReduceMinQDQSnapshot<uint8_t>(spec);
}

}  // namespace

class QnnSnapshot_ReduceMin_OpBuilderTest : public ::testing::TestWithParam<ReduceMinSpec> {};
TEST_P(QnnSnapshot_ReduceMin_OpBuilderTest, Case) { RunReduceMinSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMin_OpBuilderTest, ::testing::ValuesIn(GetReduceMinSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

namespace {

std::vector<ReduceMeanSpec> GetReduceMeanSnapshotSpecs() {
  std::vector<ReduceMeanSpec> result;
  for (const auto& spec : kReduceMeanSpecs) {
    if (std::string(spec.name) != "ReduceMeanU8Opset18") result.push_back(spec);
  }
  return result;
}

template <typename QType>
void RunReduceMeanQDQSnapshot(const ReduceMeanSpec& spec) {
  QuantParams<QType> output_params{};
  GetTestModelFn reference = [&](ModelTestBuilder& model) { BuildReduceMeanFp32Model(model, spec); };
  ASSERT_NO_FATAL_FAILURE(CalibrateReduceSnapshot<QType>(reference, spec.opset, output_params));
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceMeanInput(spec));
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput("ReduceMean", spec.opset);
  if (axes_input) g_mock_init_reg.AddTensorInt64("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
  const auto* in_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* out_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
  const auto* in_zp = RegisterReduceZeroPoint("input_zp", input_params.zero_point);
  const auto* out_zp = RegisterReduceZeroPoint("output_zp", output_params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QType, int8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", dtype, spec.shape, in_scale, in_zp)};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims ? 1 : 0)};
  if (axes_input) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, out_scale, out_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceMean", inputs, {output}, "reduce", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  ASSERT_EQ(graph.at("nodes").size(), 1u);
  const auto node = graph.at("nodes").begin().value();
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(node, "ReduceMean", {"input"}, {"output"}));
  ASSERT_NO_FATAL_FAILURE(AssertReduceMeanParameters(node, spec.axes, spec.shape.size(), spec.keepdims));
  constexpr auto qnn_dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto& tensors = graph.at("tensors");
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("input"), spec.shape, qnn_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, qnn_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertReduceMeanQuantization(tensors.at("input"), input_params.scale, input_params.zero_point));
  ASSERT_NO_FATAL_FAILURE(AssertReduceMeanQuantization(tensors.at("output"), output_params.scale, output_params.zero_point));
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reducemean");
}

void RunReduceMeanSnapshot(const ReduceMeanSpec& spec) {
  if (spec.signed_qdq)
    RunReduceMeanQDQSnapshot<int8_t>(spec);
  else
    RunReduceMeanQDQSnapshot<uint8_t>(spec);
}

}  // namespace

class QnnSnapshot_ReduceMean_OpBuilderTest : public ::testing::TestWithParam<ReduceMeanSpec> {};
TEST_P(QnnSnapshot_ReduceMean_OpBuilderTest, Case) { RunReduceMeanSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMean_OpBuilderTest, ::testing::ValuesIn(GetReduceMeanSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif
