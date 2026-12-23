// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "gtest/gtest.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduceprod_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

namespace {

const QNN_INTERFACE_VER_TYPE* reduce_validator = nullptr;
size_t reduce_validation_calls = 0;
Qnn_ErrorHandle_t reduce_validation_result = QNN_SUCCESS;

template <typename Spec, typename GraphCheck>
void RunReduceTranslation(const char* op_type, const Spec& spec, ONNXTensorElementDataType dtype,
                          GraphCheck check_graph) {
  g_mock_init_reg.clear();
  const bool axes_input = ReduceOpHasAxesInput(op_type, spec.opset);
  const std::vector<int64_t> axes_shape{static_cast<int64_t>(spec.axes.size())};
  if (axes_input) g_mock_init_reg.AddTensorInt64("axes", axes_shape, spec.axes);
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
  std::vector<OrtNodeUnitIODef> inputs{MakeMockIODef("input", dtype, spec.input_shape)};
  if (axes_input) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, axes_shape));
  }
  auto output = MakeMockIODef("output", dtype, spec.output_shape);
  const auto axes_attr = axes_input ? FakeOpAttr::MakeInt64("noop_with_empty_axes", 0)
                                    : FakeOpAttr::MakeInt64s("axes", spec.axes);
  auto node = MakeMockNodeUnit(op_type, inputs, {output}, "reduce", "", spec.opset, 0,
                               {FakeOpAttr::MakeInt64("keepdims", spec.keepdims), axes_attr});
  const auto* builder = qnn::GetOpBuilder(op_type);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(check_graph(*wrapper));
}

void AssertReduceMaxBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceMaxSpec& spec, uint32_t dtype) {
  ASSERT_NO_FATAL_FAILURE(AssertReduceMaxGraph(wrapper.GetQnnJSONGraph(), spec, dtype));
  // An axes initializer is translated into a parameter.
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

void AssertReduceProdBuilderGraph(qnn::QnnModelWrapper& wrapper, const ReduceProdSpec& spec) {
  const auto& graph = wrapper.GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto& node = nodes.begin().value();
  AssertQnnGraphNode(node, "ReduceProd", {"input"}, {"output"});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at("input"), spec.input_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), spec.output_shape, QNN_DATATYPE_FLOAT_32);
  auto axes = spec.axes;
  if (axes.empty()) {
    axes.resize(spec.input_shape.size());
    std::iota(axes.begin(), axes.end(), int64_t{0});
  } else {
    for (auto& axis : axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
    }
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
  }
  const auto& axes_params = node.at("tensor_params").at("axes");
  ASSERT_EQ(axes_params.size(), 1u);
  const auto& axes_param = axes_params.begin().value();
  EXPECT_EQ(axes_param.at("data"), nlohmann::json(axes));
  EXPECT_EQ(axes_param.at("dims"), nlohmann::json(std::vector<int64_t>{static_cast<int64_t>(axes.size())}));
  EXPECT_EQ(axes_param.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(node.at("scalar_params").at("keep_dims").at("1288"), spec.keepdims ? 1 : 0);
  // An axes initializer is translated into a parameter.
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper.GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

void AssertReduceProdRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("output"));
}

void AssertReduceProdHtpRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("input"));
  AssertReduceProdRejectedGraph(wrapper);
}

void AssertReduceMaxRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("output"));
}

void AssertReduceSumRejectedGraph(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_FALSE(wrapper.IsQnnTensorWrapperExist("output"));
}

void RunReduceMaxTranslation(const ReduceMaxSpec& spec) {
  RunReduceTranslation("ReduceMax", spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, [&](auto& wrapper) {
    AssertReduceMaxBuilderGraph(wrapper, spec, QNN_DATATYPE_FLOAT_32);
  });
}

void RunReduceSumTranslation(const ReduceSumSpec& spec) {
  const bool int32 = spec.profile == ReduceSumProfile::Int32;
  const auto dtype = int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  RunReduceTranslation("ReduceSum", spec, dtype, [&](auto& wrapper) {
    AssertReduceSumBuilderGraph(wrapper, spec, int32 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32);
  });
}

void AssertReduceAxesRejection(const char* op, int opset, bool empty_noop,
                               void (*check_graph)(const qnn::QnnModelWrapper&)) {
  g_mock_init_reg.clear();
  if (empty_noop) g_mock_init_reg.AddTensorInt64("axes", {0}, {});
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
  check_graph(*wrapper);
}

}  // namespace

class QnnUnit_ReduceMax_OpBuilderTest : public ::testing::TestWithParam<ReduceMaxSpec> {};
TEST_P(QnnUnit_ReduceMax_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceMaxTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceMax_OpBuilderTest, ::testing::ValuesIn(kReduceMaxComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceMaxSpec>& info) { return std::string(info.param.case_id); });

class QnnUnit_ReduceProd_OpBuilderTest : public ::testing::TestWithParam<ReduceProdSpec> {};
TEST_P(QnnUnit_ReduceProd_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) {
  const auto& spec = GetParam();
  RunReduceTranslation("ReduceProd", spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, [&](auto& wrapper) {
    AssertReduceProdBuilderGraph(wrapper, spec);
  });
}
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceProd_OpBuilderTest, ::testing::ValuesIn(kReduceProdComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceProdSpec>& info) { return std::string(info.param.case_id); });

class QnnUnit_ReduceSum_OpBuilderTest : public ::testing::TestWithParam<ReduceSumSpec> {};
TEST_P(QnnUnit_ReduceSum_OpBuilderTest, EmitsDeclaredDtypeShapeAndAxes) { RunReduceSumTranslation(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceSum_OpBuilderTest, ::testing::ValuesIn(kReduceSumComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceSumSpec>& info) { return std::string(info.param.case_id); });

// Enhancements: common early rejections, before QNN backend validation.
TEST(QnnUnit_ReduceMax_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceMax", 18, false, AssertReduceMaxRejectedGraph); }
TEST(QnnUnit_ReduceProd_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceProd", 18, false, AssertReduceProdRejectedGraph); }
TEST(QnnUnit_ReduceSum_ValidationTest, DynamicAxesRejected) { AssertReduceAxesRejection("ReduceSum", 13, false, AssertReduceSumRejectedGraph); }
TEST(QnnUnit_ReduceMax_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceMax", 18, true, AssertReduceMaxRejectedGraph); }
TEST(QnnUnit_ReduceProd_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceProd", 18, true, AssertReduceProdRejectedGraph); }
TEST(QnnUnit_ReduceSum_ValidationTest, EmptyAxesNoopRejected) { AssertReduceAxesRejection("ReduceSum", 13, true, AssertReduceSumRejectedGraph); }

TEST(QnnUnit_ReduceMax_ValidationTest, NegativeUnsortedAxesNormalizeToUint32) {
  RunReduceMaxTranslation({"NegativeUnsortedAxes", ReduceMaxProfile::Float, 18, {2, 3, 4}, {1, 3, 1}, {-1, 0}, true});
}

TEST(QnnUnit_ReduceSum_ValidationTest, EmptyAxesDefaultToAllDimensions) {
  RunReduceSumTranslation({"EmptyAxesDefault", ReduceSumProfile::Float, 13, {2, 2}, {1, 1}, {}, true});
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
    AssertReduceProdHtpRejectedGraph(*wrapper);
  }
}

// Parity: the real HTP validator, not a stub returning an invented rank error.
TEST(QnnUnit_ReduceSum_ValidationTest, Rank6RejectedByHtpValidator) {
  QnnRealHtpBackendContext backend;
  if (!backend.IsValid()) GTEST_SKIP() << "HTP backend unavailable";
  const auto& spec = kReduceSumRank6Spec;
  g_mock_init_reg.clear();
  g_mock_init_reg.AddTensorInt64("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
  const auto params = GetTestInputQuantParams<int8_t>(MakeReduceSumInput(spec));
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
  auto node = MakeMockQDQNodeUnit("ReduceSum", {input, axes}, {output}, "reduce", "", spec.opset, 0,
                                  {FakeOpAttr::MakeInt64("keepdims", spec.keepdims), FakeOpAttr::MakeInt64("noop_with_empty_axes", 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceSum");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_GT(reduce_validation_calls, 0u);
  EXPECT_NE(reduce_validation_result, QNN_SUCCESS);
  EXPECT_NE(std::string(status.GetErrorMessage()).find("Failed to add node"), std::string::npos)
      << status.GetErrorMessage();
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
