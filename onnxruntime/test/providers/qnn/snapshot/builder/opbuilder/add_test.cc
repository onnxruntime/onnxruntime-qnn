// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/add_models.h"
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
  auto node_unit = MakeMockQDQNodeUnit("Add", {input0, input1}, {output}, "Add_node", {}, 14);
  const auto* builder = qnn::GetOpBuilder("Add");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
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
    , QnnSnapshot_Add_OpBuilderTest, ::testing::Values(kAddSpecs[0], kAddSpecs[1]),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
