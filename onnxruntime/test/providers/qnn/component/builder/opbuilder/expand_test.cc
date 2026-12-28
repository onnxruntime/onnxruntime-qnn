// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "QnnOpDef.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

using namespace onnxruntime;
using namespace onnxruntime::qnn;

namespace onnxruntime {
namespace test {

namespace {

void InitializeExpandShape(const std::vector<int64_t>& dims) {
  MockInitSpec spec;
  spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  spec.dims = {static_cast<int64_t>(dims.size())};
  spec.raw_bytes.resize(dims.size() * sizeof(int64_t));
  std::memcpy(spec.raw_bytes.data(), dims.data(), spec.raw_bytes.size());
  g_mock_init_reg.Add("shape", std::move(spec));
}

// Returns (dims, QNN dtype) of every STATIC tensor the builder added.
std::vector<std::pair<std::vector<uint32_t>, Qnn_DataType_t>> RunExpandStatics(
    MockNodeUnit node_unit) {
  const IOpBuilder* builder = GetOpBuilder("Expand");
  EXPECT_NE(builder, nullptr);
  if (builder == nullptr) {
    return {};
  }

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings);

  auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger,
                                           /*do_op_validation=*/false);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();

  std::vector<std::pair<std::vector<uint32_t>, Qnn_DataType_t>> statics;
  for (const auto& [name, tensor] : wrapper->GetModelTensorsMap()) {
    if (tensor.GetTensorType() == QNN_TENSOR_TYPE_STATIC) {
      statics.emplace_back(tensor.GetTensorDims(), tensor.GetTensorDataType());
    }
  }
  return statics;
}

void AssertExpandFallbackGraph(const std::vector<int64_t>& input_shape,
                               const std::vector<int64_t>& requested_shape,
                               const std::vector<int64_t>& output_shape) {
  g_mock_init_reg.clear();
  InitializeExpandShape(requested_shape);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"data"};
  ctx.input_info.indices = {{"data", 0}};
  ctx.output_info.names = {"expand_out"};
  ctx.output_info.indices = {{"expand_out", 0}};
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
  auto wrapper = ctx.CreateWrapper(ModelSettings{});
  int context_token{};
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "expand"));
  auto data = MakeMockIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape);
  auto shape = MakeMockIODef("shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                             std::vector<int64_t>{static_cast<int64_t>(requested_shape.size())});
  auto output = MakeMockIODef("expand_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output_shape);
  auto node = MakeMockNodeUnit("Expand", {data, shape}, {output}, "expand_node", "", 13);
  const auto* builder = GetOpBuilder("Expand");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto multiply = nodes.begin().value();
  ASSERT_EQ(multiply.at("input_names").size(), 2u);
  const auto ones_name = multiply.at("input_names")[1].get<std::string>();
  AssertQnnGraphNode(multiply, QNN_OP_ELEMENT_WISE_MULTIPLY, {"data", ones_name}, {"expand_out"});
  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at("data"), input_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("expand_out"), output_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(ones_name), requested_shape, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("data").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("expand_out").at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_EQ(tensors.at(ones_name).at("type"), QNN_TENSOR_TYPE_STATIC);

  // Verify the actual builder-created payload, not only its allocation shape.
  const auto& ones = wrapper->GetQnnTensorWrapper(ones_name).GetQnnTensor();
  const auto& buffer = qnn::GetQnnTensorClientBuf(ones);
  size_t count = 1;
  for (int64_t dim : requested_shape) count *= static_cast<size_t>(dim);
  ASSERT_EQ(buffer.dataSize, count * sizeof(float));
  ASSERT_NE(buffer.data, nullptr);
  for (size_t i = 0; i < count; ++i) {
    float value;
    std::memcpy(&value, static_cast<const uint8_t*>(buffer.data) + i * sizeof(float), sizeof(float));
    EXPECT_FLOAT_EQ(value, 1.0f);
  }
}

}  // namespace

// Partial broadcast: [1,8,1] -> [1,8,16] needs 16 ones, not 128.
TEST(QnnUnitExpandComponentTest, MinimalOnesPartialBroadcastFloat) {
  g_mock_init_reg.clear();
  InitializeExpandShape({1, 8, 16});

  auto data = MakeMockIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            std::vector<int64_t>{1, 8, 1});
  auto shape = MakeMockIODef("shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                             std::vector<int64_t>{3});
  auto output = MakeMockIODef("expand_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              std::vector<int64_t>{1, 8, 16});
  auto node_unit = MakeMockNodeUnit("Expand", {data, shape}, {output}, "expand_node");

  auto statics = RunExpandStatics(std::move(node_unit));
  ASSERT_EQ(statics.size(), 1u);
  const auto& dims = statics[0].first;
  EXPECT_EQ(dims, (std::vector<uint32_t>{1, 1, 16}));
}

// Quantized partial broadcast: ones are minimal and UFIXED_POINT_8.
TEST(QnnUnitExpandComponentTest, MinimalOnesPartialBroadcastQuantizedUint8) {
  g_mock_init_reg.clear();
  InitializeExpandShape({1, 8, 16});
  auto scale_vi = g_mock_init_reg.AddScalarFloat("scale", 0.00392157f);
  auto zp_vi = g_mock_init_reg.AddScalarUint8("zp", 0);

  auto data = MakeMockQDQIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                               std::vector<int64_t>{1, 8, 1}, scale_vi, zp_vi);
  auto shape = MakeMockIODef("shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                             std::vector<int64_t>{3});
  auto output = MakeMockIODef("expand_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              std::vector<int64_t>{1, 8, 16});
  auto node_unit = MakeMockQDQNodeUnit("Expand", {data, shape}, {output}, "expand_node");

  auto statics = RunExpandStatics(std::move(node_unit));
  ASSERT_EQ(statics.size(), 1u);
  const auto& [dims, dtype] = statics[0];
  EXPECT_EQ(dims, (std::vector<uint32_t>{1, 1, 16}));
  EXPECT_EQ(dtype, QNN_DATATYPE_UFIXED_POINT_8);
}

// Equal shapes: ones collapse to a single element.
TEST(QnnUnitExpandComponentTest, MinimalOnesNoBroadcastSingleton) {
  g_mock_init_reg.clear();
  InitializeExpandShape({1, 8, 16});

  auto data = MakeMockIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            std::vector<int64_t>{1, 8, 16});
  auto shape = MakeMockIODef("shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                             std::vector<int64_t>{3});
  auto output = MakeMockIODef("expand_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                              std::vector<int64_t>{1, 8, 16});
  auto node_unit = MakeMockNodeUnit("Expand", {data, shape}, {output}, "expand_node");

  auto statics = RunExpandStatics(std::move(node_unit));
  ASSERT_EQ(statics.size(), 1u);
  const auto& dims = statics[0].first;
  EXPECT_EQ(dims, (std::vector<uint32_t>{1, 1, 1}));
}

// Right-aligned broadcasting is legal despite the different input ranks.
TEST(QnnUnitExpandComponentTest, FullOnesRankMismatchFallback) {
  AssertExpandFallbackGraph({16}, {1, 8, 16}, {1, 8, 16});
}

// The requested first dimension is one, but ONNX broadcasting keeps the data's two.
// The provider's minimal-ones optimization falls back to the requested shape.
TEST(QnnUnitExpandComponentTest, FullOnesRequestedShapeFallback) {
  AssertExpandFallbackGraph({2, 8, 1}, {1, 8, 16}, {2, 8, 16});
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
