// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include "test/providers/qnn/test_support/builder/opbuilder/gemm/gemm_utils.h"

namespace onnxruntime::test {
namespace {

GemmGraph GetGemmAccuracyGraph(const QnnScopedTempDir& directory) {
  namespace fs = std::filesystem;
  std::vector<fs::path> graphs;
  for (const auto& entry : fs::directory_iterator(directory.path())) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  if (graphs.size() != 1u) {
    ADD_FAILURE() << "Expected one QNN graph, found " << graphs.size() << " in " << directory.path();
    return {};
  }
  std::ifstream stream(graphs.front());
  if (!stream) {
    ADD_FAILURE() << "Could not read " << graphs.front();
    return {};
  }
  return GemmGraph::parse(stream);
}

void AssertGemmPartialAssignment(const Ort::Session& session, bool reshape) {
  bool has_qnn = false;
  bool has_cpu = false;
  bool qnn_has_output = false;
  bool cpu_has_gemm = false;
  bool cpu_has_weight_dq = false;
  for (const auto& partition : session.GetEpGraphAssignmentInfo()) {
    const bool qnn = partition.GetEpName() == kQnnExecutionProvider;
    const bool cpu = partition.GetEpName() == kCpuExecutionProvider;
    for (const auto& node : partition.GetNodes()) {
      const auto name = node.GetName();
      const auto type = node.GetOperatorType();
      has_qnn |= qnn;
      has_cpu |= cpu;
      if (qnn) {
        EXPECT_NE(type, "Gemm");
        qnn_has_output |= reshape ? type == "Reshape" : type == "QuantizeLinear";
      }
      if (cpu) {
        cpu_has_gemm |= type == "Gemm";
        cpu_has_weight_dq |= name == "B_dq" || name == "weight_dq";
      }
    }
  }
  EXPECT_TRUE(has_qnn);
  EXPECT_TRUE(has_cpu);
  EXPECT_TRUE(cpu_has_gemm);
  EXPECT_TRUE(qnn_has_output);
  if (!reshape) {
    EXPECT_TRUE(cpu_has_weight_dq);
  }
}

template <typename AssertGraph>
void RunGemmAccuracyWithGraph(const GetTestModelFn& model, ProviderOptions options, int opset, float tolerance,
                              AssertGraph assert_graph, bool residual = false) {
  QnnScopedTempDir graph_dir;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = graph_dir.path().string();
  const std::function<void(const Ort::Session&)> assignment = [](const Ort::Session& session) {
    AssertGemmPartialAssignment(session, true);
  };
  RunQnnModelTest(model, options, opset,
                  EPVerificationParams{residual ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All,
                                       ElementwiseAbsoluteVerifier(tolerance), residual ? &assignment : nullptr});
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFailure()) return;
  const auto graph = GetGemmAccuracyGraph(graph_dir);
  ASSERT_TRUE(graph.is_object());
  assert_graph(graph);
}

template <typename Out, typename AssertGraph>
void RunGemmQDQAccuracy(const GetTestModelFn& reference, const GetTestQDQModelFn<Out>& qdq,
                        ProviderOptions options, int opset, QDQTolerance tolerance,
                        AssertGraph assert_graph, bool residual = false) {
  QnnScopedTempDir graph_dir;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = graph_dir.path().string();
  std::function<void(const Ort::Session&)> assignment = [](const Ort::Session& session) {
    AssertGemmPartialAssignment(session, false);
  };
  QuantParams<Out> output_quant_params{};
  GetTestQDQModelFn<Out> capture_output_quant_params =
      [&qdq, &output_quant_params](ModelTestBuilder& builder, std::vector<QuantParams<Out>>& output) {
        ASSERT_EQ(output.size(), 1u);
        output_quant_params = output[0];
        qdq(builder, output);
      };
  TestQDQModelAccuracy(reference, capture_output_quant_params, options, opset,
                       residual ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All, tolerance,
                       ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, residual ? &assignment : nullptr);
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFailure()) return;
  const auto graph = GetGemmAccuracyGraph(graph_dir);
  ASSERT_TRUE(graph.is_object());
  assert_graph(graph, output_quant_params);
}

template <typename A, typename B>
GetTestQDQModelFn<A> BuildGemmQDQModel(const GemmQDQSpec& spec) {
  const auto inputs = MakeGemmInputs(spec.shape);
  const auto attrs = MakeGemmAttributes(spec.shape);
  const bool contrib = spec.activation == GemmPrecision::U16;
  return [inputs, attrs, contrib, omit_bias = spec.shape.beta_zero](
             ModelTestBuilder& builder, std::vector<QuantParams<A>>& output_qparams) {
    builder.graph_->set_name("qdq_gemm_graph");
    MakeTestInput(builder, "A", inputs[0]);
    const auto a = GetTestInputQuantParams<A>(inputs[0]);
    const auto a_dq = AddQDQNodePair<A>(builder, "qdq_a", "A", a.scale, a.zero_point, contrib);
    MakeTestInput(builder, "B", inputs[1]);
    const auto b = GetTestInputQuantParams<B>(inputs[1]);
    const auto b_dq = AddQDQNodePair<B>(builder, "qdq_b", "B", b.scale, b.zero_point, contrib);
    std::vector<std::string> operands{a_dq, b_dq};
    if (inputs.size() == 3 && !omit_bias) {
      operands.push_back(MakeTestQDQBiasInput(builder, "C", inputs[2], a.scale * b.scale, contrib));
    }
    builder.AddNode("gemm", "Gemm", operands, {"Y"}, kOnnxDomain, attrs);
    AddQDQNodePairWithOutputAsGraphOutput<A>(
        builder, "qdq_out", "Y", output_qparams[0].scale, output_qparams[0].zero_point, contrib);
  };
}

template <typename A, typename B>
void RunGemmQDQAccuracy(const GemmQDQSpec& spec) {
  if (spec.gate == GemmRuntimeGate::NonLinux) {
    QNN_SKIP_TEST_ON_LINUX("All-dynamic U16 Gemm has no legacy Linux inference profile");
  }
  if (spec.gate == GemmRuntimeGate::LinuxMismatch) {
    QNN_SKIP_TEST_ON_LINUX("Output value mismatch with QNN SDK 2.31");
  }
  const auto tolerance = spec.v79_tie_rounding ? GetV79OrLaterTieRoundingTolerance(7) : QDQTolerance(spec.tolerance);
  RunGemmQDQAccuracy(BuildGemmFp32Model(spec.shape), BuildGemmQDQModel<A, B>(spec), MakeGemmProviderOptions(), 13,
                     tolerance, [&spec](const GemmGraph& graph, const QuantParams<A>& params) {
                       AssertGemmGraph<A, B>(graph, spec, params, true);
                     });
}

template <typename A, typename Out>
void RunGemmQDQMixedPrecisionAccuracy(bool with_bias) {
  const GemmMixedPrecisionSpec spec{std::is_same_v<A, uint8_t>, with_bias};
  const auto inputs = MakeGemmInputs(MakeGemmMixedPrecisionShape(spec));
  const auto reference = BuildOpTestCase<float>("gemm_node", "Gemm", inputs, {}, {});
  RunGemmQDQAccuracy(reference, BuildGemmQDQMixedPrecisionModel<A, uint8_t, Out>(inputs, {}),
                     MakeGemmProviderOptions(spec), 21, QDQTolerance{},
                     [&spec](const GemmGraph& graph, const QuantParams<Out>& output) {
                       AssertGemmMixedPrecisionGraph<A>(graph, spec, output);
                     });
}

void RunGemmQDQWeightOnlyAccuracy(const GemmWeightOnlySpec& spec) {
  const auto inputs = MakeGemmInputs(MakeGemmWeightOnlyShape(spec));
  auto attrs = MakeGemmAttributes(MakeGemmWeightOnlyShape(spec));
  if (!spec.trans_b) attrs.push_back(MakeAttribute("transB", int64_t{0}));
  if (spec.alpha != 1.0f) attrs.push_back(MakeAttribute("alpha", spec.alpha));
  const auto reference = BuildOpTestCase<float>("gemm_node", "Gemm", inputs, {}, attrs);
  RunGemmQDQAccuracy(reference, BuildGemmQDQWeightOnlyModel<int8_t, uint16_t>(inputs, attrs, spec.trans_b, spec.with_weight_q), MakeGemmProviderOptions(spec), 21, QDQTolerance{}, [&spec](const GemmGraph& graph, const QuantParams<uint16_t>& output) { AssertGemmWeightOnlyGraph(graph, spec, output); }, spec.alpha != 1.0f);
}

void RunGemmQDQBlockAccuracy(const GemmBlockSpec& spec) {
  if (IsGemmBlockArchGateRequired(spec)) {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
  RunGemmAccuracyWithGraph(BuildGemmQDQBlockModel(spec), MakeGemmProviderOptions(spec), 21,
                           spec.optimize || spec.unsigned_weight ? 2e-2f : 1e-2f,
                           [&spec](const GemmGraph& graph) { AssertGemmBlockGraph(graph, spec, true); });
}

void RunGemmMatMulAddAccuracy(bool column_bias) {
  const auto model = column_bias ? BuildGemmMatMulAddColumnBroadcastModel(2, 4, 3)
                                 : BuildGemmMatMulAddModel(4, 3);
  RunGemmAccuracyWithGraph(model, MakeGemmProviderOptions(), 18, 2e-3f,
                           [column_bias](const GemmGraph& graph) { AssertGemmMatMulAddGraph(graph, column_bias); });
}

template <typename W>
void RunGemmQDQMatMulAddAccuracy() {
  constexpr bool signed_weight = std::is_same_v<W, int16_t>;
  if constexpr (signed_weight) {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
  RunGemmAccuracyWithGraph(BuildGemmQDQMatMulAddModel<uint16_t, W>(8, 16, 12, true),
                           MakeGemmMatMulAddProviderOptions(signed_weight), 21, 2e-2f,
                           [](const GemmGraph& graph) { AssertGemmQDQMatMulAddGraph(graph, signed_weight); });
}

void RunGemmQDQReshapeAccuracy(const GemmReshapeSpec& spec) {
  const auto model = BuildGemmQDQReshapeModel(spec);
  if (spec.bias_is_overridable_initializer) {
    // Verify the exact nonzero feed retained for the real comparison; the graph-only tier never runs it.
    ModelTestBuilder builder;
    model(builder);
    const auto& bias = builder.feeds_.at("bias");
    const auto* data = bias.GetTensorData<int32_t>();
    EXPECT_EQ(std::vector<int32_t>(data, data + spec.N), (std::vector<int32_t>{1000, 1001, 1002, 1003, 1004, 1005}));
  }
  RunGemmAccuracyWithGraph(model, MakeGemmProviderOptions(), 21, 2e-2f, [&spec](const GemmGraph& graph) { AssertGemmQDQReshapeGraph(graph, spec); }, spec.bias_shape.has_value());
}

void RunGemmNativeMatMulAccuracy(const GemmNativeSpec& spec) {
  RunGemmAccuracyWithGraph(BuildGemmFp32Model(MakeGemmNativeShape(spec)), MakeGemmProviderOptions(spec), 13, spec.abs_tol,
                           [&spec](const GemmGraph& graph) { AssertGemmNativeMatMulGraph(graph, spec); });
}

}  // namespace

class QnnAcc_Gemm_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmMixedPrecisionU16ActivationU8Output) {
  RunGemmQDQMixedPrecisionAccuracy<uint16_t, uint8_t>(false);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmMixedPrecisionU16ActivationU8OutputBias) {
  RunGemmQDQMixedPrecisionAccuracy<uint16_t, uint8_t>(true);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmMixedPrecisionU8ActivationU16Output) {
  RunGemmQDQMixedPrecisionAccuracy<uint8_t, uint16_t>(false);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmMixedPrecisionU8ActivationU16OutputBias) {
  RunGemmQDQMixedPrecisionAccuracy<uint8_t, uint16_t>(true);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_FloatA_PerChannelDQWeight_WeightOnly) {
  RunGemmQDQWeightOnlyAccuracy({});
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_FloatA_PerChannelDQWeight_TransB_WeightOnly) {
  RunGemmQDQWeightOnlyAccuracy({.trans_b = true});
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_FloatA_PerChannelDQWeight_WithWeightQ_WeightOnly) {
  RunGemmQDQWeightOnlyAccuracy({.with_weight_q = true});
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_FloatA_PerChannelDQWeight_Alpha2_StaysOnCpu) {
  RunGemmQDQWeightOnlyAccuracy({.alpha = 2.0f});
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Dynamic_A_Static_B_Dynamic_Bias_U8) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kDynamicBiasU8);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Dynamic_A_Dynamic_B_Dynamic_Bias_U16) {
  RunGemmQDQAccuracy<uint16_t, uint16_t>(kAllDynamicU16);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Broadcast_Bias_DynamicInputs) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kBroadcastDynamic);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Broadcast_Bias_DynamicA_StaticB_DynamicC) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kBroadcastStaticB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Broadcast_Bias_DynamicA_StaticB_StaticC) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kBroadcastStaticBC);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Dynamic_A_Static_B_Dynamic_Bias_U16) {
  RunGemmQDQAccuracy<uint16_t, uint16_t>(kDynamicBiasU16);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Dynamic_A_Static_B_Dynamic_Bias_U16Act_U8Weight) {
  RunGemmQDQAccuracy<uint16_t, uint8_t>(kDynamicBiasU16U8);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Dynamic_A_B_Static_Bias) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kStaticBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_Static_B_And_Bias) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kStaticBC);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_ZeroBeta_Static_B_And_Bias_U8) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kZeroBeta);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_TransAB_Static_B_And_Bias_U8) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kTransABStaticU8);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_TransAB_Static_B_And_Bias_U16Act_U8Weight) {
  RunGemmQDQAccuracy<uint16_t, uint8_t>(kTransABStaticU16U8);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, Gemm_TransAB_Dynamic_B_And_Bias) {
  RunGemmQDQAccuracy<uint8_t, uint8_t>(kTransABDynamic);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmFromMatMulAddNonStaticBias) {
  RunGemmMatMulAddAccuracy(false);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmFromMatMulAddColumnBroadcastBias) {
  RunGemmMatMulAddAccuracy(true);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int4_TransB0_NoBias) {
  RunGemmQDQBlockAccuracy(kBlockTransB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int4_TransB1_NoBias) {
  RunGemmQDQBlockAccuracy(kBlockPretransposed);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int4_TransA1_TransB0) {
  RunGemmQDQBlockAccuracy(kBlockTransA);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int4_TransA1_TransB1) {
  RunGemmQDQBlockAccuracy(kBlockTransAAndB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int4_TransB0_MultiBlock) {
  RunGemmQDQBlockAccuracy(kBlockMultiple);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int4_TransB0_WithBias) {
  RunGemmQDQBlockAccuracy(kBlockBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16Int8_TransB0_BlockSize4) {
  RunGemmQDQBlockAccuracy(kBlockInt8);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmBQ_U16UInt4_TransB0_NoBias) {
  RunGemmQDQBlockAccuracy(kBlockUint4);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB0_NoBias) {
  RunGemmQDQBlockAccuracy(kLpbqTransB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB1_NoBias) {
  RunGemmQDQBlockAccuracy(kLpbqPretransposed);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransA1_TransB0) {
  RunGemmQDQBlockAccuracy(kLpbqTransA);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransA1_TransB1) {
  RunGemmQDQBlockAccuracy(kLpbqTransAAndB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB0_WithBias) {
  RunGemmQDQBlockAccuracy(kLpbqBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB1_WithBias) {
  RunGemmQDQBlockAccuracy(kLpbqPretransposedBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB0_WithRank2Bias) {
  RunGemmQDQBlockAccuracy(kLpbqRank2Bias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB0_WithRank2PerChannelBias) {
  RunGemmQDQBlockAccuracy(kLpbqRank2ChannelBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int4_TransB0_MultiBlock) {
  RunGemmQDQBlockAccuracy(kLpbqMultiple);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16Int8Weight_UsesBQFullyConnected) {
  RunGemmQDQBlockAccuracy(kLpbqInt8Fallback);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmLPBQ_U16UInt4Weight_UsesBQFullyConnected) {
  RunGemmQDQBlockAccuracy(kLpbqUint4Fallback);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmMatMulAddFusion_U16Act_U8Weight_WithRelu) {
  RunGemmQDQMatMulAddAccuracy<uint8_t>();
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmMatMulAddFusion_U16Act_S16Weight_WithRelu) {
  RunGemmQDQMatMulAddAccuracy<int16_t>();
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_TransB0_1DBias) {
  RunGemmQDQReshapeAccuracy(kReshapeStaticBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_TransB1_NotAbsorbed) {
  RunGemmQDQReshapeAccuracy(kReshapeTransB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_NativeBias_NotAbsorbed) {
  RunGemmQDQReshapeAccuracy(kReshapeNativeBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQDirectFcCompatibleNativeBiasNotAbsorbed) {
  RunGemmQDQReshapeAccuracy(kReshapeNativeRowBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_DynamicQDQBias_NotAbsorbed) {
  RunGemmQDQReshapeAccuracy(kReshapeDynamicBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_OverridableQDQBias_NotAbsorbed) {
  RunGemmQDQReshapeAccuracy(kReshapeOverridableBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_TransA1_NotAbsorbed) {
  RunGemmQDQReshapeAccuracy(kReshapeTransA);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_IncompatibleBiasBroadcast_NotAbsorbed_ColumnBias) {
  RunGemmQDQReshapeAccuracy(kReshapeColumnBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmReshapeQ_Direct_IncompatibleBiasBroadcast_NotAbsorbed_UnitBias) {
  RunGemmQDQReshapeAccuracy(kReshapeUnitBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmDisableFC_NoBias_TransB0) {
  RunGemmNativeMatMulAccuracy(kNativeDefault);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmDisableFC_NoBias_TransB1) {
  RunGemmNativeMatMulAccuracy(kNativeTransB);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmDisableFC_WithBias) {
  RunGemmNativeMatMulAccuracy(kNativeBias);
}

TEST_F(QnnAcc_Gemm_AccuracyTest, GemmDisableFC_TransA1) {
  RunGemmNativeMatMulAccuracy(kNativeTransA);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
