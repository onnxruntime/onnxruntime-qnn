// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/gelu_graph_params.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {
using namespace gelu_test;
class QnnSnapshot_Gelu_OpBuilderTest : public ::testing::TestWithParam<GeluSpec> {};

TEST_P(QnnSnapshot_Gelu_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  // Compute before installing the mock global ORT API. CPU reference uses real API.
  const auto params = GetDirectGeluGraphQuantization(spec);
  OpBuilderTestContext ctx;
  g_mock_init_reg.clear();
  SetupMockInitRegistryStubs(ctx);
  const bool u16 = spec.quant == GeluQuant::U16;
  const auto dtype = u16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const auto input_scale = g_mock_init_reg.AddScalarFloat("input_scale", params.input_scale);
  const auto output_scale = g_mock_init_reg.AddScalarFloat("output_scale", params.output_scale);
  const auto input_zp = u16 ? g_mock_init_reg.AddScalarUint16("input_zp", static_cast<uint16_t>(params.input_zero_point))
                            : g_mock_init_reg.AddScalarUint8("input_zp", static_cast<uint8_t>(params.input_zero_point));
  const auto output_zp = u16 ? g_mock_init_reg.AddScalarUint16("output_zp", static_cast<uint16_t>(params.output_zero_point))
                             : g_mock_init_reg.AddScalarUint8("output_zp", static_cast<uint8_t>(params.output_zero_point));
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Gelu");
  ASSERT_NE(builder, nullptr);
  auto input = MakeMockQDQIODef("input", dtype, spec.shape, input_scale, input_zp);
  auto output = MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp);
  auto unit = MakeMockQDQNodeUnit("Gelu", {input}, {output}, "Gelu_node", "com.microsoft", 1, 0, {},
                                  u16 ? MockQDQSchema::MicrosoftV1 : MockQDQSchema::OnnxV10);
  for (const auto* qdq : {unit.Get().GetDQNodes()[0], unit.Get().GetQNodes()[0]}) {
    EXPECT_EQ(Ort::ConstNode(qdq).GetDomain(), u16 ? "com.microsoft" : "");
    EXPECT_EQ(Ort::ConstNode(qdq).GetSinceVersion(), u16 ? 1 : 10);
  }
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  ASSERT_EQ(graph.at("nodes").size(), 1u);
  const auto& node = graph.at("nodes").begin().value();
  EXPECT_EQ(node.at("type"), "Gelu");
  EXPECT_EQ(node.at("input_names"), nlohmann::json::array({"input"}));
  EXPECT_EQ(node.at("output_names"), nlohmann::json::array({"output"}));
  for (const char* name : {"input", "output"}) {
    const auto& tensor = graph.at("tensors").at(name);
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(spec.shape));
    EXPECT_EQ(tensor.at("data_type"), u16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8);
    EXPECT_EQ(tensor.at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  }
  const auto& input_q = graph.at("tensors").at("input").at("quant_params").at("scale_offset");
  const auto& output_q = graph.at("tensors").at("output").at("quant_params").at("scale_offset");
  EXPECT_FLOAT_EQ(input_q.at("scale").get<float>(), params.input_scale);
  EXPECT_EQ(input_q.at("offset").get<int32_t>(), -static_cast<int32_t>(params.input_zero_point));
  EXPECT_FLOAT_EQ(output_q.at("scale").get<float>(), params.output_scale);
  EXPECT_EQ(output_q.at("offset").get<int32_t>(), -static_cast<int32_t>(params.output_zero_point));
  AssertSnapshotJson(*wrapper, spec.name);
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Gelu_OpBuilderTest, ::testing::ValuesIn(GeluSpecs(GeluScenarioGroup::Direct)),
    [](const ::testing::TestParamInfo<GeluSpec>& info) { return std::string(info.param.name); });
}  // namespace test
}  // namespace onnxruntime
#endif
