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

void RegisterReduceMeanAxes(const std::vector<int64_t>& axes) {
  MockInitSpec spec;
  spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  spec.dims = {static_cast<int64_t>(axes.size())};
  spec.raw_bytes.resize(axes.size() * sizeof(int64_t));
  if (!axes.empty()) std::memcpy(spec.raw_bytes.data(), axes.data(), spec.raw_bytes.size());
  g_mock_init_reg.Add("axes", std::move(spec));
}

void CheckReduceMeanFloatTranslation(int opset) {
  g_mock_init_reg.clear();
  if (opset == 18) RegisterReduceMeanAxes({0, 1});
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

void CheckReduceMeanAxesRejection(bool empty_noop, const char* error) {
  g_mock_init_reg.clear();
  if (empty_noop) RegisterReduceMeanAxes({});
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
  CheckReduceMeanFloatTranslation(18);
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, ReduceMeanOpset13) {
  CheckReduceMeanFloatTranslation(13);
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, DynamicAxes_Rejected) {
  CheckReduceMeanAxesRejection(false, "must be an initializer");
}
TEST(QnnUnit_ReduceMean_OpBuilderTest, EmptyAxesNoop_Rejected) {
  CheckReduceMeanAxesRejection(true, "does not support NoOp");
}

}  // namespace test
}  // namespace onnxruntime
#endif
