// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <cstring>
#include <stdexcept>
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
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_l2_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_max_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_mean_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_min_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_sum_util.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime::test {

namespace {

// Direct Snapshot builds a mock node unit; only its CPU reference needs ONNX.
// Keep this builder local rather than coupling the mock path to session builders.
GetTestModelFn BuildReduceL2Fp32ReferenceModel(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", MakeReduceL2Input(spec));
    RecordReduceL2InputData(builder);
    std::vector<std::string> inputs{"input"};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.MakeOutput("output");
    builder.AddNode("reduce", "ReduceL2", inputs, {"output"}, "", attrs);
  };
}

// Derive direct Snapshot output QDQ from its actual tier-local float CPU reference.
template <typename QType>
inline std::vector<QuantParams<QType>> MakeReduceL2OutputQuantParams(const ReduceL2Spec& spec,
                                                                     const GetTestModelFn& build_reference) {
  ModelTestBuilder builder;
  build_reference(builder);
  const std::unordered_map<std::string, int> versions{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : versions) {
    auto* entry = builder.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  if (!builder.model_.SerializeToString(&model_data)) throw std::runtime_error("Cannot serialize ReduceL2 reference");
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model_data, "ReduceL2_reference", builder.feeds_, outputs);
  if (outputs.size() != 1u) throw std::runtime_error("ReduceL2 reference must have one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("ReduceL2 reference must be float32");
  const float* data = outputs[0].GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_float_reference", nlohmann::json(std::vector<float>(data, data + info.GetElementCount())).dump());
  return {GetDataQuantParams<QType>(gsl::span<const float>(data, info.GetElementCount()))};
}

void InitializeReduceL2AxesInitializer(const ReduceL2Spec& s) {
  if (s.opset < 18) return;
  MockInitSpec axes;
  axes.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  axes.dims = {static_cast<int64_t>(s.axes.size())};
  axes.raw_bytes.resize(s.axes.size() * sizeof(int64_t));
  std::memcpy(axes.raw_bytes.data(), s.axes.data(), axes.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(axes));
}

std::vector<FakeOpAttr> MakeReduceL2Attributes(const ReduceL2Spec& s) {
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", s.keepdims ? 1 : 0)};
  if (s.opset < 18)
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", s.axes));
  else
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", s.noop_with_empty_axes ? 1 : 0));
  return attrs;
}

template <typename QType>
void RunReduceL2QDQSnapshot(const ReduceL2Spec& s) {
  // CPU inference must finish before MockNodeUnit overrides the global OrtApi.
  const auto output_params = MakeReduceL2OutputQuantParams<QType>(s, BuildReduceL2Fp32ReferenceModel(s));
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceL2Input(s));
  g_mock_init_reg.clear();
  InitializeReduceL2AxesInitializer(s);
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
  auto output = MakeMockQDQIODef("output", s.qdq_dtype, MakeReduceL2OutputShape(s), output_scale, output_zp);
  auto unit = MakeMockQDQNodeUnit("ReduceL2", inputs, {output}, "reduce", "", s.opset, 0, MakeReduceL2Attributes(s));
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

class QnnSnapshot_ReduceL2_OpBuilder_QDQTest : public ::testing::TestWithParam<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_OpBuilder_QDQTest, Case) {
  const auto& s = GetParam();
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceL2QDQSnapshot<uint8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceL2QDQSnapshot<int8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceL2QDQSnapshot<uint16_t>(s);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceL2_OpBuilder_QDQTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

namespace {

// CPU reference/calibration finishes before the mock OrtApi is installed.
template <typename QType>
void RunReduceSnapshotCalibration(const GetTestModelFn& build, int opset,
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
  ASSERT_NO_FATAL_FAILURE(RunReduceSnapshotCalibration<QType>(BuildReduceMinFp32Model(spec, input), spec.opset,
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
  ASSERT_NO_FATAL_FAILURE(RunReduceSnapshotCalibration<QType>(reference, spec.opset, output_params));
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

namespace {

std::vector<ReduceMaxSpec> GetReduceMaxSnapshotSpecs() {
  std::vector<ReduceMaxSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (!spec.session_snapshot) result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSumSpec> GetReduceSumSnapshotSpecs() {
  std::vector<ReduceSumSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (!spec.session_snapshot) result.push_back(spec);
  }
  return result;
}

template <typename QType>
void AssertReduceMaxQDQBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceMaxSpec& spec,
                                    const QuantParams<QType>& input_params,
                                    const QuantParams<QType>& output_params) {
  const auto& graph = wrapper.GetQnnJSONGraph();
  constexpr uint32_t dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertReduceMaxGraph(graph, spec, dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  AssertReduceMaxTensorQuantization(tensors.at("input"), input_params);
  AssertReduceMaxTensorQuantization(tensors.at("output"), output_params);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
}

template <typename QType>
void AssertReduceSumQDQBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceSumSpec& spec,
                                    const QuantParams<QType>& input_params,
                                    const QuantParams<QType>& output_params) {
  const auto& graph = wrapper.GetQnnJSONGraph();
  constexpr uint32_t dtype = std::is_same_v<QType, int8_t> ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(AssertReduceSumGraph(graph, spec, dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  AssertReduceSumTensorQuantization(tensors.at("input"), input_params);
  AssertReduceSumTensorQuantization(tensors.at("output"), output_params);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
}

template <typename QType, typename Spec, typename GraphCheck>
void RunReduceQDQSnapshot(const char* op_type, const Spec& spec, const GetTestModelFn& build_float,
                          const TestInputDef<float>& input_def, GraphCheck check_graph) {
  QuantParams<QType> output_params{};
  ASSERT_NO_FATAL_FAILURE(RunReduceSnapshotCalibration<QType>(build_float, spec.opset, output_params));
  const auto input_params = GetTestInputQuantParams<QType>(input_def);
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput(op_type, spec.opset);
  const std::vector<int64_t> axes_shape{static_cast<int64_t>(spec.axes.size())};
  if (axes_input) g_mock_init_reg.AddTensorInt64("axes", axes_shape, spec.axes);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
  const auto* input_zp = RegisterReduceZeroPoint("input_zp", input_params.zero_point);
  const auto* output_zp = RegisterReduceZeroPoint("output_zp", output_params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QType, int8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockQDQIODef("input", dtype, spec.input_shape, input_scale, input_zp)};
  if (axes_input) inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, axes_shape));
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, output_scale, output_zp);
  const auto axes_attr = axes_input ? FakeOpAttr::MakeInt64("noop_with_empty_axes", 0)
                                    : FakeOpAttr::MakeInt64s("axes", spec.axes);
  auto unit = MakeMockQDQNodeUnit(op_type, inputs, {output}, "reduce", "", spec.opset, 0,
                                  {FakeOpAttr::MakeInt64("keepdims", spec.keepdims), axes_attr});
  const auto* builder = qnn::GetOpBuilder(op_type);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(check_graph(*wrapper, input_params, output_params));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.case_id, "snapshot/builder/opbuilder/reduce");
}

void RunReduceSumFp32Snapshot(const ReduceSumSpec& spec) {
  // FP16 precision is a backend execution option. Translation preserves FP32
  // graph IO; Accuracy continues to verify the actual FP16 execution path.
  g_mock_init_reg.clear();
  const std::vector<int64_t> axes_shape{static_cast<int64_t>(spec.axes.size())};
  g_mock_init_reg.AddTensorInt64("axes", axes_shape, spec.axes);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_shape);
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, axes_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
  auto unit = MakeMockNodeUnit("ReduceSum", {input, axes}, {output}, "reduce", "", spec.opset, 0, {FakeOpAttr::MakeInt64("keepdims", spec.keepdims), FakeOpAttr::MakeInt64("noop_with_empty_axes", 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceSum");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertReduceSumBuilderGraph(*wrapper, spec, QNN_DATATYPE_FLOAT_32));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.case_id, "snapshot/builder/opbuilder/reduce");
}

void RunReduceMaxSnapshot(const ReduceMaxSpec& spec) {
  const auto build_float = BuildReduceMaxFp32Model(spec);
  const auto input = MakeReduceMaxInput(spec);
  const auto check_graph = [&](auto& wrapper, const auto& input_params, const auto& output_params) {
    AssertReduceMaxQDQBuilderGraph(wrapper, spec, input_params, output_params);
  };
  if (spec.profile == ReduceMaxProfile::S8) {
    RunReduceQDQSnapshot<int8_t>("ReduceMax", spec, build_float, input, check_graph);
  } else {
    RunReduceQDQSnapshot<uint8_t>("ReduceMax", spec, build_float, input, check_graph);
  }
}

void RunReduceSumSnapshot(const ReduceSumSpec& spec) {
  if (spec.profile == ReduceSumProfile::Fp32AsFp16) {
    RunReduceSumFp32Snapshot(spec);
    return;
  }
  const auto build_float = BuildReduceSumFp32Model(spec);
  const auto input = MakeReduceSumInput(spec);
  const auto check_graph = [&](auto& wrapper, const auto& input_params, const auto& output_params) {
    AssertReduceSumQDQBuilderGraph(wrapper, spec, input_params, output_params);
  };
  if (spec.profile == ReduceSumProfile::S8) {
    RunReduceQDQSnapshot<int8_t>("ReduceSum", spec, build_float, input, check_graph);
  } else {
    RunReduceQDQSnapshot<uint8_t>("ReduceSum", spec, build_float, input, check_graph);
  }
}

}  // namespace

class QnnSnapshot_ReduceMax_OpBuilderTest : public ::testing::TestWithParam<ReduceMaxSpec> {};
TEST_P(QnnSnapshot_ReduceMax_OpBuilderTest, Case) { RunReduceMaxSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_OpBuilderTest, ::testing::ValuesIn(GetReduceMaxSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceMaxSpec>& info) { return std::string(info.param.case_id); });

class QnnSnapshot_ReduceSum_OpBuilderTest : public ::testing::TestWithParam<ReduceSumSpec> {};
TEST_P(QnnSnapshot_ReduceSum_OpBuilderTest, Case) { RunReduceSumSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_OpBuilderTest, ::testing::ValuesIn(GetReduceSumSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceSumSpec>& info) { return std::string(info.param.case_id); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
