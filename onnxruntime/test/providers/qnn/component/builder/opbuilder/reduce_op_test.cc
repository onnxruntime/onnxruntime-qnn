// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_utils.h"

namespace onnxruntime {
namespace test {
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

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
