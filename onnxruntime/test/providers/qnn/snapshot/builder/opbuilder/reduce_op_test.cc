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
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"

namespace onnxruntime::test {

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

// CPU reference/calibration finishes before the mock OrtApi is installed.
template <typename QType>
void RunReduceSnapshotCalibration(const GetTestModelFn& build, int opset, QuantParams<QType>& params) {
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
}

template <typename QType>
const OrtValueInfo* RegisterReduceZeroPoint(const char* name, QType value) {
  if constexpr (std::is_same_v<QType, int8_t>)
    return g_mock_init_reg.AddScalarInt8(name, value);
  else
    return g_mock_init_reg.AddScalarUint8(name, value);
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
