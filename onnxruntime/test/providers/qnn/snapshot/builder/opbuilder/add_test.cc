// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/add_graph_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
void RunAddSnapshot(const AddSpec& spec) {
  constexpr auto element_type = std::is_same_v<QType, uint8_t>
                                    ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                                    : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  // Resolve numerical setup through the same CPU reference before a mock
  // NodeUnit installs its global API override. Dynamic data is not a QNN initializer.
  const auto output_qparams = AddOutputQuantParams<QType>(spec);
  const auto inputs = AddInputDefs(spec.scenario);
  g_mock_init_reg.clear();

  const auto add_zp = [](const std::string& name, QType value) {
    if constexpr (std::is_same_v<QType, uint8_t>) {
      return g_mock_init_reg.AddScalarUint8(name, value);
    } else {
      return g_mock_init_reg.AddScalarUint16(name, value);
    }
  };
  const auto make_io = [add_zp, element_type](const char* name, const TestInputDef<float>& input) {
    const auto qp = GetTestInputQuantParams<QType>(input);
    const auto scale = g_mock_init_reg.AddScalarFloat(std::string(name) + "_scale", qp.scale);
    const auto zp = add_zp(std::string(name) + "_zp", qp.zero_point);
    return MakeMockQDQIODef(name, element_type, input.GetShape(), scale, zp);
  };
  const auto input0 = make_io("input0", inputs[0]);
  const auto input1 = make_io("input1", inputs[1]);
  const auto scale = g_mock_init_reg.AddScalarFloat("output_scale", output_qparams.scale);
  const auto zp = add_zp("output_zp", output_qparams.zero_point);
  const auto output = MakeMockQDQIODef("output", element_type,
                                       inputs[0].GetShape(), scale, zp);
  // Follow the registry helper's setup order: populate every scalar before
  // installing its stubs and constructing the wrapper.
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  std::vector<std::string> graph_inputs{"input0"};
  if (!inputs[1].IsInitializer()) graph_inputs.push_back("input1");
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, graph_inputs, {"output"});
  ASSERT_NE(wrapper, nullptr);
  // Add opset 17 resolves to SinceVersion 14; the QDQ group targets float Add.
  const std::string qdq_domain = std::is_same_v<QType, uint16_t> ? kMSDomain : kOnnxDomain;
  const int qdq_version = std::is_same_v<QType, uint16_t> ? 1 : 13;
  constexpr auto qdq_schema = std::is_same_v<QType, uint16_t>
                                  ? MockQDQSchema::MicrosoftV1
                                  : MockQDQSchema::OnnxV13;
  auto node_unit = MakeMockQDQNodeUnit("Add", {input0, input1}, {output}, "Add_node", {}, 14,
                                       0, {}, qdq_schema);
  EXPECT_EQ(node_unit.Get().Domain(), kOnnxDomain);
  EXPECT_EQ(node_unit.Get().SinceVersion(), 14);
  ASSERT_EQ(node_unit.Get().GetDQNodes().size(), 2u);
  ASSERT_EQ(node_unit.Get().GetQNodes().size(), 1u);
  for (const auto* node : node_unit.Get().GetDQNodes()) {
    const Ort::ConstNode dq(node);
    EXPECT_EQ(dq.GetOperatorType(), "DequantizeLinear");
    EXPECT_EQ(dq.GetDomain(), qdq_domain);
    EXPECT_EQ(dq.GetSinceVersion(), qdq_version);
  }
  const Ort::ConstNode q(node_unit.Get().GetQNodes()[0]);
  EXPECT_EQ(q.GetOperatorType(), "QuantizeLinear");
  EXPECT_EQ(q.GetDomain(), qdq_domain);
  EXPECT_EQ(q.GetSinceVersion(), qdq_version);
  const auto* builder = qnn::GetOpBuilder("Add");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_EQ(graph.at("graph").at("nodes").size(), 1u);
  ASSERT_EQ(graph.at("graph").at("tensors").size(), 3u);
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphNode(graph, "Add_node", "ElementWiseAdd", {"input0", "input1"}, {"output"}));
  constexpr auto qnn_type = std::is_same_v<QType, uint8_t> ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16;
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "input0", qnn_type, QNN_TENSOR_TYPE_APP_WRITE, inputs[0].GetShape()));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "input1", qnn_type, QNN_TENSOR_TYPE_APP_WRITE, inputs[1].GetShape()));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphTensor(graph, "output", qnn_type, QNN_TENSOR_TYPE_APP_READ, inputs[0].GetShape()));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "input0", GetTestInputQuantParams<QType>(inputs[0])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "input1", GetTestInputQuantParams<QType>(inputs[1])));
  ASSERT_NO_FATAL_FAILURE(AssertAddGraphQuantization(graph, "output", output_qparams));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name);
}

}  // namespace

class QnnSnapshot_Add_OpBuilderTest : public ::testing::TestWithParam<AddSpec> {};

TEST_P(QnnSnapshot_Add_OpBuilderTest, Case) {
  if (GetParam().scenario == AddScenario::U16) {
    RunAddSnapshot<uint16_t>(GetParam());
  } else {
    RunAddSnapshot<uint8_t>(GetParam());
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Add_OpBuilderTest, ::testing::Values(kAddU8, kAddU16),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
