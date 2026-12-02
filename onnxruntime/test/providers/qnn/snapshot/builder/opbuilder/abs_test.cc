// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Connected quantized Abs graphs, paired with the Accuracy scenarios.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "QnnOpDef.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/abs_specs.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QuantType>
void AssertAbsTensor(const nlohmann::json& tensor, const AbsSpec& spec,
                     Qnn_TensorType_t role, const QuantParams<QuantType>& qparams) {
  constexpr Qnn_DataType_t dtype = std::is_same_v<QuantType, uint16_t>
                                       ? QNN_DATATYPE_UFIXED_POINT_16
                                       : QNN_DATATYPE_UFIXED_POINT_8;
  EXPECT_EQ(tensor.at("type"), static_cast<int>(role));
  EXPECT_EQ(tensor.at("data_type"), static_cast<int>(dtype));
  EXPECT_EQ(tensor.at("dims").get<std::vector<int64_t>>(), spec.shape);
  const auto& quant = tensor.at("quant_params");
  EXPECT_EQ(quant.at("definition"), static_cast<int>(QNN_DEFINITION_DEFINED));
  EXPECT_EQ(quant.at("encoding"), static_cast<int>(QNN_QUANTIZATION_ENCODING_SCALE_OFFSET));
  EXPECT_EQ(quant.at("scale_offset").at("scale").get<float>(), qparams.scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(qparams.zero_point));
}

template <typename QuantType>
void RunAbsSnapshot(const AbsSpec& spec) {
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Abs");
  ASSERT_NE(builder, nullptr);
  const TestInputDef<float> input_def{spec.shape, false, spec.input_data};
  const auto input_qparams = GetTestInputQuantParams<QuantType>(input_def);

  // Calibrate using the same CPU F32 model as Accuracy, before the mock
  // NodeUnit installs its global fake Ort API for builder accessors.
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildOpTestCase<float>("Abs_node", "Abs", {input_def}, {}, {}),
                      /*opset_version=*/13);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "abs_snapshot_f32", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(info.GetShape(), spec.shape);
  const auto output_qparams = GetDataQuantParams<QuantType>(
      gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));

  g_mock_init_reg.clear();
  const auto input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_qparams.scale);
  const auto output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_qparams.scale);
  const OrtValueInfo* input_zp = nullptr;
  const OrtValueInfo* output_zp = nullptr;
  if constexpr (std::is_same_v<QuantType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zero_point", input_qparams.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zero_point", output_qparams.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zero_point", input_qparams.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zero_point", output_qparams.zero_point);
  }

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  constexpr auto dtype = std::is_same_v<QuantType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16
                                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  auto input = MakeMockQDQIODef("input", dtype, spec.shape, input_scale, input_zp);
  auto output = MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp);
  const std::string qdq_domain = std::is_same_v<QuantType, uint16_t> ? kMSDomain : kOnnxDomain;
  constexpr int qdq_since_version = std::is_same_v<QuantType, uint16_t> ? 1 : 13;
  constexpr auto qdq_schema = std::is_same_v<QuantType, uint16_t> ? MockQDQSchema::MicrosoftV1
                                                                  : MockQDQSchema::OnnxV13;
  auto node_unit = MakeMockQDQNodeUnit("Abs", {input}, {output}, "Abs_node", kOnnxDomain,
                                       /*since_version=*/13, /*index=*/0, {},
                                       qdq_schema);
  ASSERT_EQ(node_unit.Get().GetDQNodes().size(), 1u);
  ASSERT_EQ(node_unit.Get().GetQNodes().size(), 1u);
  const Ort::ConstNode dq_node(node_unit.Get().GetDQNodes()[0]);
  const Ort::ConstNode q_node(node_unit.Get().GetQNodes()[0]);
  EXPECT_EQ(dq_node.GetDomain(), qdq_domain);
  EXPECT_EQ(dq_node.GetSinceVersion(), qdq_since_version);
  EXPECT_EQ(q_node.GetDomain(), qdq_domain);
  EXPECT_EQ(q_node.GetSinceVersion(), qdq_since_version);
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(/*build_json_qnn_graph=*/true));

  // Prove the graph contract even when the golden store is not yet populated.
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_TRUE(nodes.is_object());
  ASSERT_EQ(nodes.size(), 1u);
  const auto& node = nodes.begin().value();
  EXPECT_EQ(node.at("type"), QNN_OP_ELEMENT_WISE_ABS);
  EXPECT_EQ(node.at("package"), QNN_OP_PACKAGE_NAME_QTI_AISW);
  EXPECT_EQ(node.at("input_names").get<std::vector<std::string>>(), std::vector<std::string>{"input"});
  EXPECT_EQ(node.at("output_names").get<std::vector<std::string>>(), std::vector<std::string>{"output"});
  EXPECT_TRUE(node.at("scalar_params").empty());
  EXPECT_TRUE(node.at("tensor_params").empty());
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(tensors.size(), 2u);
  AssertAbsTensor(tensors.at("input"), spec, QNN_TENSOR_TYPE_APP_WRITE, input_qparams);
  AssertAbsTensor(tensors.at("output"), spec, QNN_TENSOR_TYPE_APP_READ, output_qparams);
  AssertSnapshotJson(*wrapper, spec.name);
}

}  // namespace

class QnnSnapshot_Abs_OpBuilderTest : public ::testing::TestWithParam<AbsSpec> {};

TEST_P(QnnSnapshot_Abs_OpBuilderTest, Case) {
  if (GetParam().data_type == AbsDataType::UInt16) {
    RunAbsSnapshot<uint16_t>(GetParam());
  } else {
    RunAbsSnapshot<uint8_t>(GetParam());
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Abs_OpBuilderTest, ::testing::ValuesIn(kAbsSpecs),
    [](const ::testing::TestParamInfo<AbsSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
