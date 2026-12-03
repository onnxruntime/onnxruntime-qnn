// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/infra/mock_init_registry.h"
#include "test/providers/qnn/infra/mock_node_unit.h"

namespace onnxruntime {
namespace test {
namespace {

struct QdqTestInputs {
  OrtNodeUnitIODef input;
  OrtNodeUnitIODef output;
};

QdqTestInputs MakeQdqTestInputs(ONNXTensorElementDataType dtype) {
  g_mock_init_reg.clear();
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", 0.05f);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", 0.1f);
  const bool is_uint16 = dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  const auto* input_zp = is_uint16 ? g_mock_init_reg.AddScalarUint16("input_zp", 32768)
                                   : g_mock_init_reg.AddScalarUint8("input_zp", 128);
  const auto* output_zp = is_uint16 ? g_mock_init_reg.AddScalarUint16("output_zp", 0)
                                    : g_mock_init_reg.AddScalarUint8("output_zp", 0);
  const std::vector<int64_t> shape{1, 2, 3};
  return {MakeMockQDQIODef("input", dtype, shape, input_scale, input_zp),
          MakeMockQDQIODef("output", dtype, shape, output_scale, output_zp)};
}

void AssertQdqSchemaAndIO(const MockNodeUnit& holder, const QdqTestInputs& expected,
                          const std::string& qdq_domain, int qdq_since_version) {
  const auto& unit = holder.Get();
  EXPECT_EQ(unit.UnitType(), OrtNodeUnit::Type::QDQGroup);
  // The target version is independent of every Q/DQ schema under test.
  EXPECT_EQ(unit.OpType(), "Relu");
  EXPECT_EQ(unit.Domain(), "");
  EXPECT_EQ(unit.SinceVersion(), 6);
  ASSERT_EQ(unit.GetDQNodes().size(), 1u);
  ASSERT_EQ(unit.GetQNodes().size(), 1u);
  const Ort::ConstNode dq_node(unit.GetDQNodes()[0]);
  const Ort::ConstNode q_node(unit.GetQNodes()[0]);
  EXPECT_EQ(dq_node.GetOperatorType(), "DequantizeLinear");
  EXPECT_EQ(q_node.GetOperatorType(), "QuantizeLinear");
  EXPECT_EQ(dq_node.GetDomain(), qdq_domain);
  EXPECT_EQ(q_node.GetDomain(), qdq_domain);
  EXPECT_EQ(dq_node.GetSinceVersion(), qdq_since_version);
  EXPECT_EQ(q_node.GetSinceVersion(), qdq_since_version);
  ASSERT_EQ(unit.Inputs().size(), 1u);
  ASSERT_EQ(unit.Outputs().size(), 1u);
  const auto& input = unit.Inputs()[0];
  const auto& output = unit.Outputs()[0];
  EXPECT_EQ(input.name, expected.input.name);
  EXPECT_EQ(output.name, expected.output.name);
  EXPECT_EQ(input.type, expected.input.type);
  EXPECT_EQ(output.type, expected.output.type);
  EXPECT_EQ(input.shape, expected.input.shape);
  EXPECT_EQ(output.shape, expected.output.shape);
  ASSERT_TRUE(input.quant_param.has_value());
  ASSERT_TRUE(output.quant_param.has_value());
  EXPECT_EQ(input.quant_param->scale, expected.input.quant_param->scale);
  EXPECT_EQ(input.quant_param->zero_point, expected.input.quant_param->zero_point);
  EXPECT_EQ(output.quant_param->scale, expected.output.quant_param->scale);
  EXPECT_EQ(output.quant_param->zero_point, expected.output.quant_param->zero_point);
  EXPECT_FALSE(input.quant_param->axis.has_value());
  EXPECT_FALSE(output.quant_param->axis.has_value());
  EXPECT_FALSE(input.quant_param->block_size.has_value());
  EXPECT_FALSE(output.quant_param->block_size.has_value());
}

}  // namespace

TEST(QnnUnit_MockNodeUnitTest, QdqDefaultsToStandardV13PreservingIO) {
  const auto data = MakeQdqTestInputs(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
  // Omit the schema argument to protect existing default-argument consumers.
  const auto unit = MakeMockQDQNodeUnit("Relu", {data.input}, {data.output}, "relu", "", 6);
  AssertQdqSchemaAndIO(unit, data, "", 13);
}

TEST(QnnUnit_MockNodeUnitTest, QdqStandardV10PreservesSchemaAndIO) {
  const auto data = MakeQdqTestInputs(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
  const auto unit = MakeMockQDQNodeUnit("Relu", {data.input}, {data.output}, "relu", "", 6, 0, {},
                                        MockQDQSchema::OnnxV10);
  AssertQdqSchemaAndIO(unit, data, "", 10);
}

TEST(QnnUnit_MockNodeUnitTest, QdqMicrosoftV1PreservesSchemaAndIO) {
  const auto data = MakeQdqTestInputs(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
  const auto unit = MakeMockQDQNodeUnit("Relu", {data.input}, {data.output}, "relu", "", 6, 0, {},
                                        MockQDQSchema::MicrosoftV1);
  AssertQdqSchemaAndIO(unit, data, "com.microsoft", 1);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
