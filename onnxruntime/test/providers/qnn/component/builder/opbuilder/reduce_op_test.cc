// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "gtest/gtest.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduceprod_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

namespace {

void AssertReduceL2AxesRejected(const std::vector<int64_t>& shape, bool noop, const char* diagnostic) {
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto data = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              noop ? std::vector<int64_t>{2, 2} : std::vector<int64_t>{1, 1});
  auto unit = MakeMockNodeUnit("ReduceL2", {data, axes}, {output}, "reduce", "", 18, 0,
                               {FakeOpAttr::MakeInt64("noop_with_empty_axes", noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, true);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(diagnostic), std::string::npos);
  // Processing input precedes axes validation; no output or decomposition tensor may be emitted.
  EXPECT_EQ(wrapper->GetModelTensorsMap().size(), 1u);
  EXPECT_EQ(wrapper->GetModelTensorsMap().count("output"), 0u);
}

void AssertReduceL2PerChannelRejected(bool input_per_channel) {
  g_mock_init_reg.clear();
  const auto* scales = g_mock_init_reg.AddTensorFloat("scales", {2}, {0.1f, 0.2f});
  const auto* zero_points = g_mock_init_reg.AddTensorUint8("zero_points", {2}, {128, 128});
  const auto* scale = g_mock_init_reg.AddScalarFloat("scale", 0.1f);
  const auto* zero_point = g_mock_init_reg.AddScalarUint8("zero_point", 128);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  // Both channel dimensions are two; default Q/DQ axis=1 is valid for these shapes.
  auto data = MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{2, 2},
                               input_per_channel ? scales : scale, input_per_channel ? zero_points : zero_point);
  auto output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{1, 2},
                                 input_per_channel ? scale : scales, input_per_channel ? zero_point : zero_points);
  auto unit = MakeMockQDQNodeUnit("ReduceL2", {data}, {output}, "reduce", "", 13, 0,
                                  {FakeOpAttr::MakeInt64s("axes", {0}), FakeOpAttr::MakeInt64("keepdims", 1)});
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, unit, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find("ReduceL2 operator does not support per-channel quantized input/output"),
            std::string::npos);
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
}

}  // namespace

TEST(QnnUnit_ReduceL2_ComponentTest, RejectDynamicAxes) {
  AssertReduceL2AxesRejected({2}, false, "must be an initializer");
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectNonVectorAxes) {
  AssertReduceL2AxesRejected({1, 2}, false, "must have shape [M]");
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectEmptyAxesNoOp) {
  AssertReduceL2AxesRejected({0}, true, "does not support NoOp for reduction operators with empty axes");
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectPerChannelInput) {
  AssertReduceL2PerChannelRejected(true);
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectPerChannelOutput) {
  AssertReduceL2PerChannelRejected(false);
}

// The two CPU legacy cases expose common standalone selection and float32
// translation. Isolate those contracts without qualifying HTP runtime precision.
class QnnUnit_ReduceL2_Component_FloatTest : public ::testing::TestWithParam<ReduceL2Spec> {};

TEST_P(QnnUnit_ReduceL2_Component_FloatTest, StandaloneFloatDecomposition) {
  const auto& s = GetParam();
  g_mock_init_reg.clear();
  if (s.opset >= 18) {
    MockInitSpec axes;
    axes.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    axes.dims = {static_cast<int64_t>(s.axes.size())};
    axes.raw_bytes.resize(s.axes.size() * sizeof(int64_t));
    std::memcpy(axes.raw_bytes.data(), s.axes.data(), axes.raw_bytes.size());
    g_mock_init_reg.Add("axes", std::move(axes));
  }
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", s.keepdims ? 1 : 0)};
  std::vector<OrtNodeUnitIODef> inputs{MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, s.input_shape)};
  if (s.opset >= 18) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(s.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", s.noop_with_empty_axes ? 1 : 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", s.axes));
  }
  auto mock = MakeMockNodeUnit("ReduceL2", inputs,
                               {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, MakeReduceL2OutputShape(s))},
                               "reduce", "", s.opset, 0, std::move(attrs));
  // Copy the fake node into a one-node graph, retaining its mock-owned values
  // and attributes, then construct a NodeUnit at the graph's actual node address.
  FakeGraph graph{{*reinterpret_cast<const FakeNode*>(&mock.Get().GetNode())}};
  OrtNodeUnit unit(graph.nodes[0].AsNode(), Ort::GetApi());
  // Fusion selection reads graph-output metadata through the global OrtApi.
  // Preserve the mock's node/attribute API and supply the real boundary here.
  OrtApi node_api = Ort::GetApi();
  node_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* value, bool* is_output) noexcept -> OrtStatus* {
    *is_output = reinterpret_cast<const FakeValueInfo*>(value)->name == "output";
    return nullptr;
  };
  OrtGlobalApiOverride node_api_guard(&node_api);
  int context_token{};
  OpBuilderTestContext ctx;
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  SetupMockInitRegistryStubs(ctx);
  ctx.backend_manager.BackendType() = qnn::QnnBackendType::HTP;
  ctx.input_info.names = {"input"};
  ctx.input_info.indices = {{"input", 0}};
  ctx.output_info.names = {"output"};
  ctx.output_info.indices = {{"output", 0}};
  std::vector<std::string> validated_ops;
  ctx.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&validated_ops);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle, Qnn_OpConfig_t config) {
    reinterpret_cast<std::vector<std::string>*>(handle)->emplace_back(config.v1.typeName);
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph_handle) {
    *graph_handle = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) {
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) {
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  qnn::ModelSettings settings{};
  qnn::QnnModelWrapper wrapper(*graph.AsGraph(), ctx.api_ptrs, ctx.ort_logger,
                               *ctx.backend_manager.Get(), ctx.input_info, ctx.output_info, settings);
  // The runtime emitter requires an initialized graph before composing tensors.
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper.CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token),
                                     "reduce"));
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups;
  const std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_units{{graph.nodes[0].AsNode(), &unit}};
  ASSERT_TRUE(qnn::GetQnnNodeGroups(groups, wrapper, node_units, 1, ctx.ort_logger).IsOK());
  ASSERT_EQ(groups.size(), 1u);
  EXPECT_EQ(groups[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups[0]->GetTargetNodeUnit(), &unit);
  ASSERT_EQ(groups[0]->GetNodeUnits().size(), 1u);
  EXPECT_EQ(groups[0]->GetNodeUnits()[0], &unit);
  auto status = groups[0]->IsSupported(wrapper, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(validated_ops, (std::vector<std::string>{QNN_OP_ELEMENT_WISE_MULTIPLY, QNN_OP_REDUCE_SUM,
                                                     QNN_OP_ELEMENT_WISE_SQUARE_ROOT}));
  status = groups[0]->AddToModelBuilder(wrapper, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper.ComposeQnnGraph(true));
  AssertReduceL2Graph(wrapper.GetQnnJSONGraph(), s);
  for (const auto& [name, tensor] : wrapper.GetModelTensorsMap()) {
    SCOPED_TRACE(name);
    EXPECT_EQ(tensor.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceL2_Component_FloatTest, ::testing::ValuesIn(kReduceL2FloatSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

namespace {

void SetupReduceComponentEmission(OpBuilderTestContext& ctx) {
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
}

inline const std::vector<ReduceMinSpec> kReduceMinComponentSpecs = {
    {"ReduceMinOpset18", ReduceMinProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}},
    {"ReduceMinOpset13", ReduceMinProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}},
};

void AssertReduceMinEmission(const ReduceMinSpec& spec, const std::vector<int64_t>& expected_axes) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupReduceComponentEmission(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int context_token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce_min"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
  std::vector<OrtNodeUnitIODef> inputs{input};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", spec.keepdims ? 1 : 0)};
  if (spec.opset >= 18) {
    g_mock_init_reg.AddTensorInt64("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.axes.size())}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", spec.axes));
  }
  auto node = MakeMockNodeUnit("ReduceMin", inputs, {output}, "reduce", "", spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  auto expected = spec;
  expected.axes = expected_axes;
  AssertReduceMinGraph(wrapper->GetQnnJSONGraph(), expected, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));  // Parameter, not a data input.
}

void AssertReduceMinAxesRejection(bool empty_noop) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  static int validation_calls;
  validation_calls = 0;
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ++validation_calls;
    return QNN_SUCCESS;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            std::vector<int64_t>{empty_noop ? 0 : 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              empty_noop ? std::vector<int64_t>{2, 2} : std::vector<int64_t>{2, 1});
  if (empty_noop) g_mock_init_reg.AddTensorInt64("axes", {0}, {});
  auto node = MakeMockNodeUnit("ReduceMin", {input, axes}, {output}, "reduce", "", 18, 0,
                               {FakeOpAttr::MakeInt64("noop_with_empty_axes", empty_noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(empty_noop ? "does not support NoOp" : "must be an initializer"),
            std::string::npos)
      << status.GetErrorMessage();
  EXPECT_EQ(validation_calls, 0);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

class QnnUnit_ReduceMin_OpBuilderTest : public ::testing::TestWithParam<ReduceMinSpec> {};

TEST_P(QnnUnit_ReduceMin_OpBuilderTest, EmitsMinWithAxesAndDeclaredFp32Shapes) {
  AssertReduceMinEmission(GetParam(), GetParam().axes);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_ReduceMin_OpBuilderTest, ::testing::ValuesIn(kReduceMinComponentSpecs),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

TEST(QnnUnit_ReduceMin_EnhancementTest, NegativeAxesSorted_NoKeepDims) {
  AssertReduceMinEmission({"NegativeAxesSorted_NoKeepDims", ReduceMinProfile::Float, 18, {2, 3, 4}, {2}, {-1, 1}, false},
                          {1, 2});
}

TEST(QnnUnit_ReduceMin_EnhancementTest, EmptyAxes_DefaultAllDimensions) {
  AssertReduceMinEmission({"EmptyAxes_DefaultAllDimensions", ReduceMinProfile::Float, 18, {2, 2}, {1, 1}, {}}, {0, 1});
}

TEST(QnnUnit_ReduceMin_EnhancementTest, DynamicAxes_RejectedBeforeBackendValidation) {
  AssertReduceMinAxesRejection(false);
}

TEST(QnnUnit_ReduceMin_EnhancementTest, EmptyAxesNoOp_RejectedBeforeBackendValidation) {
  AssertReduceMinAxesRejection(true);
}

TEST(QnnUnit_ReduceMin_EnhancementTest, SharedAxesInitializer_EmitsConnectedReductions) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddTensorInt64("axes", {1}, {1});
  OpBuilderTestContext ctx;
  SetupReduceComponentEmission(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int context_token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce_min_shared"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 3});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{1});
  auto intermediate = MakeMockIODef("intermediate", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 1});
  const auto* builder = qnn::GetOpBuilder("ReduceMin");
  ASSERT_NE(builder, nullptr);
  // MockNodeUnit owns a global API override; keep only one holder alive.
  {
    auto first = MakeMockNodeUnit("ReduceMin", {input, axes}, {intermediate}, "first", "", 18, 0);
    const auto status = builder->AddToModelBuilder(*wrapper, first, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  {
    auto second = MakeMockNodeUnit("ReduceMin", {intermediate, axes}, {output}, "second", "", 18, 1);
    const auto status = builder->AddToModelBuilder(*wrapper, second, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 2u);
  size_t first_count = 0;
  size_t second_count = 0;
  for (const auto& node : nodes) {
    if (node.at("output_names") == nlohmann::json::array({"intermediate"})) {
      ++first_count;
      AssertReduceMinNode(node, "input", "intermediate", {1}, true);
    } else {
      ++second_count;
      AssertReduceMinNode(node, "intermediate", "output", {1}, true);
    }
  }
  EXPECT_EQ(first_count, 1u);
  EXPECT_EQ(second_count, 1u);
  AssertQnnGraphTensor(graph.at("tensors").at("input"), {2, 3}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(graph.at("tensors").at("intermediate"), {2, 1}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(graph.at("tensors").at("output"), {2, 1}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("intermediate").GetTensorType(), QNN_TENSOR_TYPE_NATIVE);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(g_mock_init_reg.name_to_vi.size(), 1u);
}

namespace {

void AssertReduceMeanFp32Translation(int opset) {
  g_mock_init_reg.clear();
  if (opset == 18) g_mock_init_reg.AddTensorInt64("axes", {2}, {0, 1});
  OpBuilderTestContext ctx;
  SetupReduceComponentEmission(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  int context_token{};
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "reduce"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1});
  std::vector<OrtNodeUnitIODef> inputs{input};
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeInt64("keepdims", 1)};
  if (opset == 18) {
    inputs.push_back(MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2}));
    attrs.push_back(FakeOpAttr::MakeInt64("noop_with_empty_axes", 0));
  } else {
    attrs.push_back(FakeOpAttr::MakeInt64s("axes", {0, 1}));
  }
  auto node = MakeMockNodeUnit("ReduceMean", inputs, {output}, "reduce", "", opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("ReduceMean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto graph = wrapper->GetQnnJSONGraph();
  const auto& nodes = graph.at("graph").at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  // The emitter owns unique node names. The contract is the one connected
  // ReduceMean node, independent of the generated JSON key.
  SCOPED_TRACE(graph.dump());
  const auto reduce = nodes.begin().value();
  AssertQnnGraphNode(reduce, "ReduceMean", {"input"}, {"output"});
  AssertReduceMeanParameters(reduce, {0, 1}, 2, true);
  const auto& tensors = graph.at("graph").at("tensors");
  AssertQnnGraphTensor(tensors.at("input"), {2, 2}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), {1, 1}, QNN_DATATYPE_FLOAT_32);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("axes"));
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
}

void AssertReduceMeanAxesRejection(bool empty_noop, const char* error) {
  g_mock_init_reg.clear();
  if (empty_noop) g_mock_init_reg.AddTensorInt64("axes", {0}, {});
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            std::vector<int64_t>{empty_noop ? 0 : 1});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              empty_noop ? std::vector<int64_t>{2, 2} : std::vector<int64_t>{2, 1});
  auto node = MakeMockNodeUnit("ReduceMean", {input, axes}, {output}, "reduce", "", 18, 0,
                               {FakeOpAttr::MakeInt64("keepdims", 1),
                                FakeOpAttr::MakeInt64("noop_with_empty_axes", empty_noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceMean");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(error), std::string::npos) << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

// These assert the common translation contract from CPU legacy cases; mock
// tensors do not execute their random inputs or establish CPU backend numerics.
TEST(QnnUnit_ReduceMean_OpBuilderTest, ReduceMeanOpset18) {
  AssertReduceMeanFp32Translation(18);
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, ReduceMeanOpset13) {
  AssertReduceMeanFp32Translation(13);
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, DynamicAxes_Rejected) {
  AssertReduceMeanAxesRejection(false, "must be an initializer");
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, EmptyAxesNoop_Rejected) {
  AssertReduceMeanAxesRejection(true, "does not support NoOp");
}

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
