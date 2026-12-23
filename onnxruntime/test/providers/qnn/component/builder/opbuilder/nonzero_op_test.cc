// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_utils.h"

namespace onnxruntime {
namespace test {

namespace {

void InstallNonZeroGraphStubs(OpBuilderTestContext& ctx) {
  g_mock_init_reg.clear();
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  SetupMockInitRegistryStubs(ctx);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  ctx.qnn_validator_interface.backendValidateOpConfig = ctx.qnn_interface.backendValidateOpConfig;
}

void AssertNonZeroFp16Translation(bool graph_output) {
  int context_token{};
  OpBuilderTestContext ctx;
  InstallNonZeroGraphStubs(ctx);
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
  // The native-output test translates only NonZero. Do not register a fictitious
  // downstream graph output: ComposeQnnGraph requires every graph I/O tensor.
  auto wrapper = MakeSnapshotWrapper(ctx, {"X"}, graph_output ? std::vector<std::string>{"Y"} : std::vector<std::string>{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token),
                                      "nonzero_component"));
  auto input = MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, std::vector<int64_t>{2, 3});
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2, 6});
  auto node = MakeMockNodeUnit("NonZero", {input}, {output}, "nonzero_node", "", 11);
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroTranslation(wrapper->GetQnnJSONGraph(), "X", "Y", {2, 3},
                                                   QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_16, graph_output));
  EXPECT_EQ(wrapper->GetQnnJSONGraph().at("graph").at("nodes").size(), graph_output ? 3u : 2u);
}

// Only NonZero is translated. The legal consumers' metadata lets its actual
// IsOpSupported path inspect every immediate consumer without a live backend.
void AssertNonZeroConsumerSupport(bool include_unsupported) {
  OpBuilderTestContext ctx;
  InstallNonZeroGraphStubs(ctx);
  ctx.input_info.names = {"X"};
  ctx.input_info.indices = {{"X", 0}};
  ctx.output_info.names = {"Y"};
  ctx.output_info.indices = {{"Y", 0}};
  FakeValueInfo input{"X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {5}};
  FakeValueInfo output{"Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, 5}};
  FakeValueInfo shape{"reshape_shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}};
  MockInitSpec shape_spec;
  shape_spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  shape_spec.dims = {1};
  const int64_t reshape_dimension = 5;
  shape_spec.raw_bytes.resize(sizeof(reshape_dimension));
  std::memcpy(shape_spec.raw_bytes.data(), &reshape_dimension, sizeof(reshape_dimension));
  g_mock_init_reg.Add("reshape_shape", std::move(shape_spec));
  FakeValueInfo reshaped{"reshaped", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {5}};
  FakeValueInfo other{"other", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                      include_unsupported ? std::vector<int64_t>{1, 5} : std::vector<int64_t>{5, 1}};
  FakeNode nonzero{"nonzero_node", "NonZero", "", 11, {&input}, {&output}};
  FakeNode reshape{"reshape_node", "Reshape", "", 13, {&output, &shape}, {&reshaped}};
  FakeNode consumer{"other_node", include_unsupported ? "Identity" : "Transpose", "", 13, {&output}, {&other}};
  output.producer = &nonzero;
  output.consumers = {&reshape, &consumer};
  // The initializer registry's type-info stubs only describe registry values.
  // Construct the node with the maintained fake graph API so X/Y keep their
  // real metadata, as MakeMockNodeUnit does. The wrapper retains the registry.
  OrtApi node_api{};
  InstallFakeGraphApiStubs(node_api);
  OrtGlobalApiOverride node_api_guard(&node_api);
  OrtNodeUnit node(nonzero.AsNode(), node_api);
  ASSERT_EQ(node.Inputs().size(), 1u);
  ASSERT_EQ(node.Outputs().size(), 1u);
  ASSERT_TRUE(node.Inputs()[0].shape.has_value());
  ASSERT_TRUE(node.Outputs()[0].shape.has_value());
  ASSERT_EQ(*node.Inputs()[0].shape, (std::vector<int64_t>{5}));
  ASSERT_EQ(*node.Outputs()[0].shape, (std::vector<int64_t>{1, 5}));
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  ASSERT_EQ(node.GetOutputNodes(ctx.stub_ort_api).size(), 2u);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  if (include_unsupported) {
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(std::string(status.GetErrorMessage()).find("consumer op 'Identity'"), std::string::npos);
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("Y"));
  } else {
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_TRUE(wrapper->IsQnnTensorWrapperExist("Y"));
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("Y").GetTensorDims(), (std::vector<uint32_t>{1, 5}));
  }
}

}  // namespace

// Backend profile is HTP, but rejection occurs at the static-shape boundary,
// before runtime/backend validation. No graph or numerical partner is needed;
// the unchanged legacy case retains its session/CPU-fallback checks.
TEST(QnnUnit_NonZero_OpBuilderTest, NonZero_DynamicOutputShape_Negative) {
  OpBuilderTestContext ctx;
  InstallNonZeroGraphStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 3});
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2, -1});
  auto node = MakeMockNodeUnit("NonZero", {input}, {output}, "nonzero_node", "", 11);
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find("output shape must be static"), std::string::npos);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("X"));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("Y"));
}

TEST(QnnUnit_NonZero_OpBuilderTest, Fp16InputHasNoExtraInputCast) {
  AssertNonZeroFp16Translation(true);
}

TEST(QnnUnit_NonZero_OpBuilderTest, NativeIndicesAreInt32WithoutGraphOutputCast) {
  AssertNonZeroFp16Translation(false);
}

TEST(QnnUnit_NonZero_OpBuilderTest, AcceptsMultipleAllowedConsumers) {
  AssertNonZeroConsumerSupport(false);
}

TEST(QnnUnit_NonZero_OpBuilderTest, RejectsUnsupportedConsumerAmongMultipleConsumers) {
  AssertNonZeroConsumerSupport(true);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
