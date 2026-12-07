// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Focused counterpart of simple_op_test.cc. Keep each operator's applicable
// tiers and scenario catalog together; framework owners remain in their shared files.
#if !defined(ORT_MINIMAL_BUILD) &&    \
    (QNN_EP_INTERNAL_SYMBOL_ACCESS || \
     (QNN_EP_ENABLE_ACCURACY_TESTS && \
      (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))))

#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/add_test_utils.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/add_graph_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#endif

namespace onnxruntime {
namespace test {
namespace {
namespace add {

struct AddSpec {
  const char* name;
  AddScenario scenario;
  int opset;
};

// The first five IDs correspond to distinct legacy dtype/options/skip profiles.
// StaticBroadcastU8 is an enhancement, not a replacement for a legacy case.
constexpr AddSpec kAddU8{"BinaryOp_Add4D", AddScenario::U8, 17};
constexpr AddSpec kAddU16{"BinaryOp_Add4D_U16", AddScenario::U16, 17};
constexpr AddSpec kAddExplicitConvert{"Add_U8_U16_Convert", AddScenario::ExplicitConvert, 18};
// Partial assignment has no single-partition Snapshot; Accuracy may be compiled out.
[[maybe_unused]] constexpr AddSpec kAddMixedSignedness{"Add_U8_S8_SameWidthSignednessMixed", AddScenario::MixedSignedness, 21};
constexpr AddSpec kAddFP64{"BinaryOp_Add4D_FP64", AddScenario::FP64, 17};
constexpr AddSpec kAddStaticBroadcastU8{"Add_U8_StaticBroadcast", AddScenario::StaticBroadcastU8, 17};

GetTestModelFn BuildAddFloatModel(const AddSpec& spec) {
  return spec.scenario == AddScenario::FP64
             ? BuildAddFP64Model()
             : BuildOpTestCase<float>("Add_node", "Add", AddInputDefs(spec.scenario), {}, {}, kOnnxDomain);
}

template <typename QType>
GetTestQDQModelFn<QType> BuildAddQDQModel(const AddSpec& spec) {
  const auto inputs = AddInputDefs(spec.scenario);
  if constexpr (std::is_same_v<QType, uint16_t>) {
    if (spec.scenario == AddScenario::ExplicitConvert) {
      return BuildQDQConvertAddTestCase(inputs[0], inputs[1]);
    }
  } else {
    if (spec.scenario == AddScenario::MixedSignedness) {
      return BuildQDQBinaryMixedDtypeTestCase<uint8_t, int8_t, uint8_t>("Add", inputs[0], inputs[1]);
    }
  }
  return BuildQDQOpTestCase<QType>("Add_node", "Add", inputs, {}, {}, kOnnxDomain,
                                   spec.scenario == AddScenario::U16);
}

ProviderOptions AddProviderOptions(const AddSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (spec.scenario == AddScenario::FP64) {
    options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  } else {
    options["offload_graph_io_quantization"] = "0";
  }
  return options;
}

// CPU F32 output-derived encoding, identical to TestQDQModelAccuracy. The
// caller must run this before installing a mock global OrtApi override.
template <typename QType>
QuantParams<QType> AddOutputQuantParams(const AddSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildAddFloatModel(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "add_snapshot_f32", model->builder.feeds_, outputs);
  QNN_ASSERT(outputs.size() == 1);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  QNN_ASSERT(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  return GetDataQuantParams<QType>(
      gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}

// Accuracy retains the legacy simple-op architecture/OS registration boundary.
#if QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

const std::vector<AddSpec> kAddSpecs = {
    kAddU8, kAddU16, kAddExplicitConvert, kAddMixedSignedness, kAddFP64, kAddStaticBroadcastU8};

class QnnAcc_Add_AccuracyTest : public QnnHTPBackendTests,
                                public ::testing::WithParamInterface<AddSpec> {};

TEST_P(QnnAcc_Add_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const auto options = AddProviderOptions(spec);
  if (spec.scenario == AddScenario::FP64) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    RunQnnModelTest(WithAddSetupEvidence(BuildAddFloatModel(spec), spec.opset), options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3)});
  } else if (spec.scenario == AddScenario::U16 || spec.scenario == AddScenario::ExplicitConvert) {
    TestQDQModelAccuracy(WithAddSetupEvidence(BuildAddFloatModel(spec), spec.opset), WithAddQDQSetupEvidence<uint16_t>(BuildAddQDQModel<uint16_t>(spec), spec.opset), options, spec.opset,
                         ExpectedEPNodeAssignment::All);
  } else {
    // Some means at least one QNN node, not a guarantee that Add falls back.
    // Same-width signedness is deliberately left to backend validation.
    const auto assignment = spec.scenario == AddScenario::MixedSignedness
                                ? ExpectedEPNodeAssignment::Some
                                : ExpectedEPNodeAssignment::All;
    TestQDQModelAccuracy(WithAddSetupEvidence(BuildAddFloatModel(spec), spec.opset), WithAddQDQSetupEvidence<uint8_t>(BuildAddQDQModel<uint8_t>(spec), spec.opset), options, spec.opset, assignment);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Add_AccuracyTest, ::testing::ValuesIn(kAddSpecs),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

#endif  // QNN_EP_ENABLE_ACCURACY_TESTS && legacy architecture/OS gate

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

// Direct OpBuilder Snapshot: quantized Add translation and effective encodings.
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
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/add");
}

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

// Session Snapshot: optimizer/partition graph contracts.
// These multi-node contracts need the optimizer/partition path. Add's direct
// builder cannot prove Cast-FP64 lowering or preservation of an explicit QDQ bridge.
class QnnSnapshot_Add_SessionTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<AddSpec> {};

TEST_P(QnnSnapshot_Add_SessionTest, Case) {
  const auto& spec = GetParam();
  auto options = AddProviderOptions(spec);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  if (spec.scenario == AddScenario::FP64) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    AssertSessionSnapshotJson(BuildAddFloatModel(spec), options, spec.opset, spec.name,
                              "session_snapshot/builder/opbuilder/add", __FILE__, AssertAddFP64SessionGraph);
  } else if (spec.scenario == AddScenario::ExplicitConvert) {
    const auto output_qparams = AddOutputQuantParams<uint16_t>(spec);
    const auto qdq_fn = BuildAddQDQModel<uint16_t>(spec);
    const GetTestModelFn build = [qdq_fn, output_qparams](ModelTestBuilder& builder) {
      std::vector<QuantParams<uint16_t>> qparams{output_qparams};
      qdq_fn(builder, qparams);
    };
    AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "session_snapshot/builder/opbuilder/add", __FILE__,
                              [output_qparams](const nlohmann::json& graph) {
                                AssertAddExplicitConvertSessionGraph(graph, output_qparams);
                              });
  } else {
    const auto output_qparams = AddOutputQuantParams<uint8_t>(spec);
    const auto qdq_fn = BuildAddQDQModel<uint8_t>(spec);
    const GetTestModelFn build = [qdq_fn, output_qparams](ModelTestBuilder& builder) {
      std::vector<QuantParams<uint8_t>> qparams{output_qparams};
      qdq_fn(builder, qparams);
    };
    AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "session_snapshot/builder/opbuilder/add", __FILE__,
                              [output_qparams](const nlohmann::json& graph) {
                                AssertAddStaticBroadcastSessionGraph(graph, output_qparams);
                              });
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Add_SessionTest, ::testing::Values(kAddExplicitConvert, kAddFP64, kAddStaticBroadcastU8),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

}  // namespace add
}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !ORT_MINIMAL_BUILD && (accuracy || internal symbols)
