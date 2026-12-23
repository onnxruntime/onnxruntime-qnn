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
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_mock_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<ReduceSpec> GetReduceMaxSnapshotSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (std::string(spec.name) != "ReduceMaxU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSpec> GetReduceSumSnapshotSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (std::string(spec.name) != "ReduceSumU8Opset13") result.push_back(spec);
  }
  return result;
}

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

template <typename QType>
void RunReduceQDQSnapshot(const ReduceSpec& spec) {
  QuantParams<QType> output_params;
  ASSERT_NO_FATAL_FAILURE(CalibrateReduceSnapshot<QType>(BuildReduceFp32Model(spec), spec.opset, output_params));
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceInput(spec));
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput(spec.op_type, spec.opset);
  if (axes_input) SetupReduceAxesInitializer(spec.axes);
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
  if (axes_input) inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                 std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
  auto output = MakeMockQDQIODef("output", dtype, spec.output_shape, output_scale, output_zp);
  auto unit = MakeMockQDQNodeUnit(spec.op_type, inputs, {output}, "reduce", "", spec.opset, 0, MakeReduceMockAttributes(spec));
  const auto* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  constexpr uint32_t qnn_dtype = std::is_same_v<QType, int8_t> ? 0x0308u : 0x0408u;
  ASSERT_NO_FATAL_FAILURE(AssertReduceGraph(graph, spec, qnn_dtype));
  const auto& tensors = graph.at("graph").at("tensors");
  ASSERT_NO_FATAL_FAILURE(AssertReduceQuantization(tensors.at("input"), input_params));
  ASSERT_NO_FATAL_FAILURE(AssertReduceQuantization(tensors.at("output"), output_params));
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reduce");
}

void RunReduceSnapshot(const ReduceSpec& spec) {
  if (spec.profile == ReduceProfile::Fp32AsFp16) {
    // FP16 precision is a backend execution option. Translation preserves FP32
    // graph IO; Accuracy continues to verify the actual FP16 execution path.
    g_mock_init_reg.clear();
    SetupReduceAxesInitializer(spec.axes);
    OpBuilderTestContext ctx;
    SetupMockInitRegistryStubs(ctx);
    QnnRealHtpBackendManagerContext htp;
    if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
    auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
    ASSERT_NE(wrapper, nullptr);
    auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_shape);
    auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                              std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())});
    auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
    auto unit = MakeMockNodeUnit(spec.op_type, {input, axes}, {output}, "reduce", "", spec.opset, 0, MakeReduceMockAttributes(spec));
    const auto* builder = qnn::GetOpBuilder(spec.op_type);
    ASSERT_NE(builder, nullptr);
    const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
    ASSERT_NO_FATAL_FAILURE(AssertReduceGraph(wrapper->GetQnnJSONGraph(), spec, QNN_DATATYPE_FLOAT_32));
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
    if (::testing::Test::HasFailure()) return;
    AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/reduce");
  } else if (spec.profile == ReduceProfile::S8) {
    RunReduceQDQSnapshot<int8_t>(spec);
  } else {
    RunReduceQDQSnapshot<uint8_t>(spec);
  }
}

}  // namespace

class QnnSnapshot_ReduceMax_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceMax_OpBuilderTest, Case) { RunReduceSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_OpBuilderTest, ::testing::ValuesIn(GetReduceMaxSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSum_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSum_OpBuilderTest, Case) { RunReduceSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_OpBuilderTest, ::testing::ValuesIn(GetReduceSumSnapshotSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
