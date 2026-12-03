// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

// Framework NodeUnit/TensorInfo contract, reached by a legal DQ -> Gelu ->
// float graph output. This does not assert backend acceptance or numerics.
TEST(QnnUnit_Gelu_NodeUnitTest, NoOutputQPreservesQDQInputAndFloatOutput) {
  OpBuilderTestContext ctx;
  g_mock_init_reg.clear();
  SetupMockInitRegistryStubs(ctx);
  auto scale = g_mock_init_reg.AddScalarFloat("scale", 0.125f);
  auto zp = g_mock_init_reg.AddScalarUint8("zp", 128);
  auto input = MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                std::vector<int64_t>{1, 2, 3}, scale, zp);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 2, 3});
  auto unit = MakeMockQDQNodeUnit("Gelu", {input}, {output}, "gelu", "com.microsoft", 1);
  const auto& node_unit = unit.Get();
  EXPECT_EQ(node_unit.UnitType(), OrtNodeUnit::Type::QDQGroup);
  ASSERT_EQ(node_unit.GetDQNodes().size(), 1u);
  EXPECT_TRUE(node_unit.GetQNodes().empty());
  const auto target_inputs = Ort::ConstNode(&node_unit.GetNode()).GetInputs();
  const auto target_outputs = Ort::ConstNode(&node_unit.GetNode()).GetOutputs();
  ASSERT_EQ(target_inputs.size(), 1u);
  ASSERT_EQ(target_outputs.size(), 1u);
  EXPECT_EQ(target_inputs[0].GetProducerNode().node, node_unit.GetDQNodes()[0]);
  EXPECT_TRUE(target_outputs[0].GetConsumers().empty());
  ASSERT_EQ(node_unit.Inputs().size(), 1u);
  ASSERT_EQ(node_unit.Outputs().size(), 1u);
  EXPECT_EQ(node_unit.Inputs()[0].name, "input");
  ASSERT_TRUE(node_unit.Inputs()[0].quant_param.has_value());
  EXPECT_EQ(node_unit.Inputs()[0].quant_param->scale, scale);
  EXPECT_EQ(node_unit.Inputs()[0].quant_param->zero_point, zp);
  EXPECT_EQ(node_unit.Outputs()[0].name, "output");
  EXPECT_EQ(node_unit.Outputs()[0].type, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  EXPECT_FALSE(node_unit.Outputs()[0].quant_param.has_value());
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  qnn::TensorInfo in{}, out{};
  ASSERT_TRUE(wrapper->GetTensorInfo(node_unit.Inputs()[0], in).IsOK());
  ASSERT_TRUE(wrapper->GetTensorInfo(node_unit.Outputs()[0], out).IsOK());
  EXPECT_EQ(in.shape, (std::vector<uint32_t>{1, 2, 3}));
  EXPECT_EQ(out.shape, in.shape);
  EXPECT_EQ(in.qnn_data_type, QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(out.qnn_data_type, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(in.quant_param.Get().quantizationEncoding, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(in.quant_param.Get().scaleOffsetEncoding.scale, 0.125f);
  EXPECT_EQ(in.quant_param.Get().scaleOffsetEncoding.offset, -128);
  EXPECT_EQ(out.quant_param.Get().encodingDefinition, QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(out.quant_param.Get().quantizationEncoding, QNN_QUANTIZATION_ENCODING_UNDEFINED);
}

}  // namespace test
}  // namespace onnxruntime
#endif
