// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void InitializeReduceMeanAxesInitializer(const std::vector<int64_t>& axes) {
  MockInitSpec spec;
  spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  spec.dims = {static_cast<int64_t>(axes.size())};
  spec.raw_bytes.resize(axes.size() * sizeof(int64_t));
  if (!axes.empty()) std::memcpy(spec.raw_bytes.data(), axes.data(), spec.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(spec));
}

void AssertReduceMeanFp32Translation(int opset) {
  g_mock_init_reg.clear();
  if (opset == 18) InitializeReduceMeanAxesInitializer({0, 1});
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
  const auto& reduce = nodes.begin().value();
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
  if (empty_noop) InitializeReduceMeanAxesInitializer({});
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

}  // namespace test
}  // namespace onnxruntime
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void SetupReduceMinEmission(OpBuilderTestContext& ctx) {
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

void AssertReduceMinEmission(const ReduceMinSpec& spec, const std::vector<int64_t>& expected_axes) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupReduceMinEmission(ctx);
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
  SetupReduceMinEmission(ctx);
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

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
