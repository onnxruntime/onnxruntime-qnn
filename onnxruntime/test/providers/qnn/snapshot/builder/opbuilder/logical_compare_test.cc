// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/logical_compare_specs.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime::test {
namespace {

void RunLogicalCompareSnapshot(const LogicalCompareSpec& spec) {
  const auto* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);
  g_mock_init_reg.clear();
  auto* scale = g_mock_init_reg.AddScalarFloat("scale", spec.scale);
  auto* zp = g_mock_init_reg.AddScalarUint8("zp", spec.zero_point);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input0", "input1"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto input0 = MakeMockQDQIODef("input0", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.shape, scale, zp);
  auto input1 = MakeMockQDQIODef("input1", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.shape, scale, zp);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.shape);
  auto unit = MakeMockQDQNodeUnit(spec.op_type, {input0, input1}, {output}, "logical_op", "", spec.opset);
  auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));

  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto& node = nodes.begin().value();
  EXPECT_EQ(node.at("type"), spec.qnn_op_type);
  EXPECT_EQ(node.at("input_names"), nlohmann::json::array({"input0", "input1"}));
  EXPECT_EQ(node.at("output_names"), nlohmann::json::array({"output"}));
  const auto& tensors = graph.at("tensors");
  for (const auto* name : {"input0", "input1"}) {
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_UFIXED_POINT_8);
    EXPECT_EQ(tensor.at("dims"), spec.shape);
    const auto& quant = tensor.at("quant_params");
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), spec.scale);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(spec.zero_point));
  }
  EXPECT_EQ(tensors.at("output").at("data_type"), QNN_DATATYPE_BOOL_8);
  EXPECT_EQ(tensors.at("output").at("dims"), spec.shape);
  AssertSnapshotJson(*wrapper, spec.name);
}

}  // namespace

class QnnSnapshot_LogicalCompare_OpBuilderTest : public ::testing::TestWithParam<LogicalCompareSpec> {};

TEST_P(QnnSnapshot_LogicalCompare_OpBuilderTest, Case) {
  RunLogicalCompareSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_LogicalCompare_OpBuilderTest, ::testing::ValuesIn(kLogicalCompareSpecs),
    [](const ::testing::TestParamInfo<LogicalCompareSpec>& i) { return std::string(i.param.name); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
