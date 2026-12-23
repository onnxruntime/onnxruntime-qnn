// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_mock_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"

namespace onnxruntime {
namespace test {

namespace {

inline const std::vector<ReduceSpec> kReduceMaxComponentSpecs{
    {"ReduceMaxOpset18", "ReduceMax", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxOpset13", "ReduceMax", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
};

inline const std::vector<ReduceSpec> kReduceProdComponentSpecs{
    {"ReduceProdOpset18_SlightlyInaccurate_WindowsLinuxX64", "ReduceProd", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {3.21289f, -5.9981f, -1.72799f, 6.27263f}},
    {"ReduceProdOpset18", "ReduceProd", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, -8.2f, 0.0f, 10.0f}},
    {"ReduceProdOpset13", "ReduceProd", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, -8.2f, 0.0f, 10.0f}},
};

inline const std::vector<ReduceSpec> kReduceSumComponentSpecs{
    {"ReduceSumOpset13_Int32", "ReduceSum", ReduceProfile::Int32, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset11_Int32", "ReduceSum", ReduceProfile::Int32, 11, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset13_Float", "ReduceSum", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceSumOpset11_Float", "ReduceSum", ReduceProfile::Float, 11, {2, 2}, {1, 1}, {0, 1}, true},
};

const QNN_INTERFACE_VER_TYPE* reduce_validator = nullptr;
size_t reduce_validation_calls = 0;
Qnn_ErrorHandle_t reduce_validation_result = QNN_SUCCESS;

void RunReduceTranslation(const ReduceSpec& spec) {
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput(spec.op_type, spec.opset);
  if (axes_input) SetupReduceAxesInitializer(spec.axes);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"input"};
  ctx.input_info.indices = {{"input", 0}};
  ctx.output_info.names = {"output"};
  ctx.output_info.indices = {{"output", 0}};
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_TENSOR_NO_ERROR;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_GRAPH_NO_ERROR;
  };
  // Common declared-shape/axes/dtype translation, without CPU-backend inference or validation.
  // Explicit CPU metadata allows INT32 and ReduceProd to reach that common builder boundary.
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::CPU);
  int context_token{};
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce"));
  const auto dtype = spec.profile == ReduceProfile::Int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<OrtNodeUnitIODef> inputs{MakeMockIODef("input", dtype, spec.input_shape)};
  if (axes_input) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
  }
  auto output = MakeMockIODef("output", dtype, spec.output_shape);
  auto node = MakeMockNodeUnit(spec.op_type, inputs, {output}, "reduce", "", spec.opset, 0, MakeReduceMockAttributes(spec));
  const auto* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertReduceGraph(wrapper->GetQnnJSONGraph(), spec,
                                            spec.profile == ReduceProfile::Int32 ? 0x0032u : 0x0232u));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));  // initializer becomes a parameter, not a data edge
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

void AssertReduceAxesRejection(const char* op, bool empty_noop) {
  const int opset = std::string(op) == "ReduceSum" ? 13 : 18;
  g_mock_init_reg.clear();
  if (empty_noop) SetupReduceAxesInitializer({});
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::CPU);
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            std::vector<int64_t>{empty_noop ? 0 : 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto node = MakeMockNodeUnit(op, {input, axes}, {output}, "reduce", "", opset, 0,
                               {FakeOpAttr::MakeInt64("noop_with_empty_axes", empty_noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder(op);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(empty_noop ? "does not support NoOp" : "must be an initializer"),
            std::string::npos)
      << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

class QnnUnit_ReduceMax_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnUnit_ReduceMax_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceMax_OpBuilderTest, ::testing::ValuesIn(kReduceMaxComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnUnit_ReduceProd_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnUnit_ReduceProd_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceProd_OpBuilderTest, ::testing::ValuesIn(kReduceProdComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnUnit_ReduceSum_OpBuilderTest : public ::testing::TestWithParam<ReduceSpec> {};
TEST_P(QnnUnit_ReduceSum_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceSum_OpBuilderTest, ::testing::ValuesIn(kReduceSumComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

// Enhancements: common early rejections, before QNN backend validation.
TEST(QnnUnit_ReduceMax_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceMax", false); }
TEST(QnnUnit_ReduceProd_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceProd", false); }
TEST(QnnUnit_ReduceSum_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceSum", false); }
TEST(QnnUnit_ReduceMax_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceMax", true); }
TEST(QnnUnit_ReduceProd_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceProd", true); }
TEST(QnnUnit_ReduceSum_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceSum", true); }

TEST(QnnUnit_ReduceMax_ValidationTest, NegativeUnsortedAxesNormalizeToUint32) {
  RunReduceTranslation({"NegativeUnsortedAxes", "ReduceMax", ReduceProfile::Float, 18, {2, 3, 4}, {1, 3, 1}, {-1, 0}, true});
}

TEST(QnnUnit_ReduceSum_ValidationTest, EmptyAxesDefaultToAllDimensions) {
  RunReduceTranslation({"EmptyAxesDefault", "ReduceSum", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {}, true});
}

TEST(QnnUnit_ReduceProd_ValidationTest, HtpRejectedBeforeTranslation) {
  for (int opset : {13, 18}) {
    SCOPED_TRACE(opset);
    OpBuilderTestContext ctx;
    auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
    auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
    auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1});
    auto node = MakeMockNodeUnit("ReduceProd", {input}, {output}, "reduce", "", opset);
    const auto* builder = qnn::GetOpBuilder("ReduceProd");
    ASSERT_NE(builder, nullptr);
    const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(std::string(status.GetErrorMessage()).find("not supported by HTP backend"), std::string::npos);
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("input"));
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
  }
}

// Parity: the real HTP validator, not a stub returning an invented rank error.
TEST(QnnUnit_ReduceSum_ValidationTest, Rank6RejectedByHtpValidator) {
  QnnRealHtpBackendContext backend;
  if (!backend.IsValid()) GTEST_SKIP() << "HTP backend unavailable";
  const auto& spec = kReduceSumRank6Spec;
  g_mock_init_reg.clear();
  SetupReduceAxesInitializer(spec.axes);
  const auto params = GetTestInputQuantParams<int8_t>(MakeReduceInput(spec));
  const auto* scale = g_mock_init_reg.AddScalarFloat("scale", params.scale);
  const auto* zp = g_mock_init_reg.AddScalarInt8("zp", params.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.qnn_validator_interface = backend.qnn_interface;
  ctx.validator_backend_handle = backend.backend_handle;
  reduce_validator = &backend.qnn_interface;
  reduce_validation_calls = 0;
  ctx.qnn_validator_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle,
                                                           Qnn_OpConfig_t config) -> Qnn_ErrorHandle_t {
    ++reduce_validation_calls;
    reduce_validation_result = reduce_validator->backendValidateOpConfig(handle, config);
    return reduce_validation_result;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, spec.input_shape, scale, zp);
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{1});
  auto output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, spec.output_shape, scale, zp);
  auto node = MakeMockQDQNodeUnit("ReduceSum", {input, axes}, {output}, "reduce", "", 13, 0, MakeReduceMockAttributes(spec));
  const auto* builder = qnn::GetOpBuilder("ReduceSum");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_GT(reduce_validation_calls, 0u);
  EXPECT_NE(reduce_validation_result, QNN_SUCCESS);
  EXPECT_NE(std::string(status.GetErrorMessage()).find("Failed to add node"), std::string::npos)
      << status.GetErrorMessage();
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
