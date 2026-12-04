// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

using namespace onnxruntime;
using namespace onnxruntime::qnn;

namespace onnxruntime {
namespace test {
namespace {

struct EmittedNode {
  std::string type;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
};

thread_local std::vector<EmittedNode> emitted_nodes;

void CaptureGraph(OpBuilderTestContext& ctx) {
  emitted_nodes.clear();
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) {
    return static_cast<Qnn_ErrorHandle_t>(QNN_TENSOR_NO_ERROR);
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t config) {
    EmittedNode node{config.v1.typeName, {}, {}};
    for (uint32_t i = 0; i < config.v1.numOfInputs; ++i) {
      node.inputs.emplace_back(GetQnnTensorName(config.v1.inputTensors[i]));
    }
    for (uint32_t i = 0; i < config.v1.numOfOutputs; ++i) {
      node.outputs.emplace_back(GetQnnTensorName(config.v1.outputTensors[i]));
    }
    emitted_nodes.push_back(std::move(node));
    return static_cast<Qnn_ErrorHandle_t>(QNN_GRAPH_NO_ERROR);
  };
}

void RunMixedPrecisionAdd(bool graph_output, size_t narrow_index) {
  g_mock_init_reg.clear();
  const auto scale_narrow = g_mock_init_reg.AddScalarFloat("scale_in0", 0.0335f);
  const auto zp_narrow = g_mock_init_reg.AddScalarUint8("zp_in0", 114);
  const auto scale_wide = g_mock_init_reg.AddScalarFloat("scale_in1", 0.00017949f);
  const auto zp_wide = g_mock_init_reg.AddScalarUint16("zp_in1", 46009);
  const auto scale_out = g_mock_init_reg.AddScalarFloat("scale_out", 0.04008f);
  const auto zp_out = g_mock_init_reg.AddScalarUint8("zp_out", 165);

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  CaptureGraph(ctx);
  if (graph_output) {
    ctx.output_info.names.push_back("add_out");
    ctx.output_info.indices["add_out"] = 0;
  }
  auto wrapper = ctx.CreateWrapper(ModelSettings{});
  const std::vector<int64_t> shape{1, 4};
  const std::string narrow_name = narrow_index == 0 ? "in0" : "in1";
  const std::string wide_name = narrow_index == 0 ? "in1" : "in0";
  const auto narrow = MakeMockQDQIODef(narrow_name, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, shape,
                                       scale_narrow, zp_narrow);
  const auto wide = MakeMockQDQIODef(wide_name, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, shape,
                                     scale_wide, zp_wide);
  const auto out = MakeMockQDQIODef("add_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, shape, scale_out, zp_out);
  const std::vector<OrtNodeUnitIODef> inputs = narrow_index == 0
                                                   ? std::vector<OrtNodeUnitIODef>{narrow, wide}
                                                   : std::vector<OrtNodeUnitIODef>{wide, narrow};
  auto node_unit = MakeMockQDQNodeUnit("Add", inputs, {out}, "Add_6", {}, 14);
  const auto* builder = GetOpBuilder("Add");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph());

  ASSERT_EQ(emitted_nodes.size(), 3u);
  const auto& input_convert = emitted_nodes[0];
  const auto& add = emitted_nodes[1];
  const auto& output_convert = emitted_nodes[2];
  EXPECT_EQ(input_convert.type, QNN_OP_CONVERT);
  EXPECT_EQ(add.type, QNN_OP_ELEMENT_WISE_ADD);
  EXPECT_EQ(output_convert.type, QNN_OP_CONVERT);
  EXPECT_EQ(input_convert.inputs, std::vector<std::string>{narrow_name});
  ASSERT_EQ(input_convert.outputs.size(), 1u);
  ASSERT_EQ(add.inputs.size(), 2u);
  EXPECT_EQ(add.inputs[narrow_index], input_convert.outputs[0]);
  EXPECT_EQ(add.inputs[1 - narrow_index], wide_name);
  ASSERT_EQ(add.outputs.size(), 1u);
  EXPECT_EQ(output_convert.inputs, add.outputs);
  EXPECT_EQ(output_convert.outputs, std::vector<std::string>{"add_out"});

  const auto& converted_input = wrapper->GetQnnTensorWrapper(input_convert.outputs[0]);
  const auto& native_output = wrapper->GetQnnTensorWrapper(add.outputs[0]);
  for (const auto* tensor : {&converted_input, &native_output}) {
    EXPECT_EQ(tensor->GetTensorType(), QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(tensor->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_16);
    EXPECT_EQ(tensor->GetTensorDims(), (std::vector<uint32_t>{1, 4}));
  }
  const auto& output = wrapper->GetQnnTensorWrapper("add_out");
  EXPECT_EQ(output.GetTensorType(), graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
  EXPECT_EQ(output.GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(output.GetTensorDims(), (std::vector<uint32_t>{1, 4}));
  const auto& encoding = output.GetQnnQuantParams().Get().scaleOffsetEncoding;
  EXPECT_NEAR(encoding.scale, 0.04008f, 1e-7f);
  EXPECT_EQ(encoding.offset, -165);
}

}  // namespace

// tetracode#21892: APP_READ output must be produced by the final Convert,
// with a native U16 Add result and no disconnected precision intermediates.
TEST(QnnUnit_MixedPrecisionConvertTest, Add_U8_U16_To_U8_GraphOutput) {
  RunMixedPrecisionAdd(true, 0);
}

TEST(QnnUnit_MixedPrecisionConvertTest, Add_U8_U16_To_U8_Internal) {
  RunMixedPrecisionAdd(false, 0);
}

TEST(QnnUnit_MixedPrecisionConvertTest, Add_U16_U8_To_U8_ConvertsSecondInput) {
  RunMixedPrecisionAdd(true, 1);
}

TEST(QnnUnit_MixedPrecisionConvertTest, Add_U8_S8_LeavesSignednessForBackendValidation) {
  g_mock_init_reg.clear();
  const auto scale = g_mock_init_reg.AddScalarFloat("scale", 0.1f);
  const auto u8_zp = g_mock_init_reg.AddScalarUint8("u8_zp", 0);
  const auto s8_zp = g_mock_init_reg.AddScalarInt8("s8_zp", 0);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  CaptureGraph(ctx);
  auto wrapper = ctx.CreateWrapper(ModelSettings{});
  const std::vector<int64_t> shape{1, 4};
  const auto u8 = MakeMockQDQIODef("u8", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, shape, scale, u8_zp);
  const auto s8 = MakeMockQDQIODef("s8", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, shape, scale, s8_zp);
  const auto out = MakeMockQDQIODef("out", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, shape, scale, u8_zp);
  auto node_unit = MakeMockQDQNodeUnit("Add", {u8, s8}, {out}, "add", {}, 14);
  const auto* builder = GetOpBuilder("Add");
  ASSERT_NE(builder, nullptr);
  // Stub graph emission proves the width-alignment policy, not backend acceptance.
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph());
  ASSERT_EQ(emitted_nodes.size(), 1u);
  EXPECT_EQ(emitted_nodes[0].type, QNN_OP_ELEMENT_WISE_ADD);
  EXPECT_EQ(emitted_nodes[0].inputs, (std::vector<std::string>{"u8", "s8"}));
  EXPECT_EQ(emitted_nodes[0].outputs, std::vector<std::string>{"out"});
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("u8").GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("s8").GetTensorDataType(), QNN_DATATYPE_SFIXED_POINT_8);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
