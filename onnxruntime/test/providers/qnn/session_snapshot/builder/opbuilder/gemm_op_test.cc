// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/gemm/gemm_utils.h"

namespace onnxruntime::test {
namespace {

template <typename CheckGraph>
void RunGemmSessionSnapshot(const GetTestModelFn& model, ProviderOptions options, int opset, CheckGraph assert_graph) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  TryEnableQNNSaver(options);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  AssertSessionSnapshotJson(model, std::move(options), opset, info->name(), {}, assert_graph, __FILE__);
}

template <typename A, typename Out>
void RunGemmQDQMixedPrecisionSessionSnapshot(bool with_bias) {
  const GemmMixedPrecisionSpec spec{std::is_same_v<A, uint8_t>, with_bias};
  const auto inputs = MakeGemmInputs(MakeGemmMixedPrecisionShape(spec));
  const auto reference = BuildOpTestCase<float>("gemm_node", "Gemm", inputs, {}, {});
  const auto output = MakeGemmOutputQuantParams<Out>(reference, 21);
  const auto qdq = BuildGemmQDQMixedPrecisionModel<A, uint8_t, Out>(inputs, {});
  const auto model = [output, qdq](ModelTestBuilder& builder) {
    std::vector<QuantParams<Out>> params{output};
    qdq(builder, params);
  };
  RunGemmSessionSnapshot(model, MakeGemmProviderOptions(spec), 21,
                         [&spec, output](const GemmGraph& graph) { AssertGemmMixedPrecisionGraph<A>(graph, spec, output); });
}

void RunGemmQDQWeightOnlySessionSnapshot(const GemmWeightOnlySpec& spec) {
  const auto inputs = MakeGemmInputs(MakeGemmWeightOnlyShape(spec));
  auto attrs = MakeGemmAttributes(MakeGemmWeightOnlyShape(spec));
  if (!spec.trans_b) attrs.push_back(MakeAttribute("transB", int64_t{0}));
  if (spec.alpha != 1.0f) attrs.push_back(MakeAttribute("alpha", spec.alpha));
  const auto reference = BuildOpTestCase<float>("gemm_node", "Gemm", inputs, {}, attrs);
  const auto output = MakeGemmOutputQuantParams<uint16_t>(reference, 21);
  const auto qdq = BuildGemmQDQWeightOnlyModel<int8_t, uint16_t>(inputs, attrs, spec.trans_b, spec.with_weight_q);
  const auto model = [output, qdq](ModelTestBuilder& builder) {
    std::vector<QuantParams<uint16_t>> params{output};
    qdq(builder, params);
  };
  RunGemmSessionSnapshot(model, MakeGemmProviderOptions(spec), 21,
                         [&spec, output](const GemmGraph& graph) { AssertGemmWeightOnlyGraph(graph, spec, output); });
}

void RunGemmQDQBlockSessionSnapshot(const GemmBlockSpec& spec) {
  if (IsGemmBlockArchGateRequired(spec)) {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
  RunGemmSessionSnapshot(BuildGemmQDQBlockModel(spec), MakeGemmProviderOptions(spec), 21,
                         [&spec](const GemmGraph& graph) { AssertGemmBlockGraph(graph, spec, true); });
}

void RunGemmMatMulAddSessionSnapshot(bool column_bias) {
  const auto model = column_bias ? BuildGemmMatMulAddColumnBroadcastModel(2, 4, 3)
                                 : BuildGemmMatMulAddModel(4, 3);
  RunGemmSessionSnapshot(model, MakeGemmProviderOptions(), 18,
                         [column_bias](const GemmGraph& graph) { AssertGemmMatMulAddGraph(graph, column_bias); });
}

template <typename W>
void RunGemmQDQMatMulAddSessionSnapshot() {
  constexpr bool signed_weight = std::is_same_v<W, int16_t>;
  if constexpr (signed_weight) {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
  RunGemmSessionSnapshot(BuildGemmQDQMatMulAddModel<uint16_t, W>(8, 16, 12, true),
                         MakeGemmMatMulAddProviderOptions(signed_weight), 21,
                         [](const GemmGraph& graph) { AssertGemmQDQMatMulAddGraph(graph, signed_weight); });
}

void RunGemmQDQReshapeSessionSnapshot(const GemmReshapeSpec& spec) {
  const auto build = BuildGemmQDQReshapeModel(spec);
  const auto model = [&](ModelTestBuilder& builder) {
    build(builder);
    if (spec.bias_is_overridable_initializer) {
      const auto& entries = builder.graph_->initializer();
      const auto it = std::find_if(entries.begin(), entries.end(), [](const auto& tensor) {
        return tensor.name() == "bias";
      });
      ASSERT_NE(it, entries.end());
      EXPECT_EQ(it->raw_data(), std::string(static_cast<size_t>(spec.N) * sizeof(int32_t), '\0'));
    }
  };
  RunGemmSessionSnapshot(model, MakeGemmProviderOptions(), 21,
                         [&spec](const GemmGraph& graph) { AssertGemmQDQReshapeGraph(graph, spec); });
}

}  // namespace

class QnnSnapshot_Gemm_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmMixedPrecisionU16ActivationU8Output) {
  RunGemmQDQMixedPrecisionSessionSnapshot<uint16_t, uint8_t>(false);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmMixedPrecisionU16ActivationU8OutputBias) {
  RunGemmQDQMixedPrecisionSessionSnapshot<uint16_t, uint8_t>(true);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmMixedPrecisionU8ActivationU16Output) {
  RunGemmQDQMixedPrecisionSessionSnapshot<uint8_t, uint16_t>(false);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmMixedPrecisionU8ActivationU16OutputBias) {
  RunGemmQDQMixedPrecisionSessionSnapshot<uint8_t, uint16_t>(true);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, Gemm_FloatA_PerChannelDQWeight_WeightOnly) {
  RunGemmQDQWeightOnlySessionSnapshot({});
}

TEST_F(QnnSnapshot_Gemm_SessionTest, Gemm_FloatA_PerChannelDQWeight_TransB_WeightOnly) {
  RunGemmQDQWeightOnlySessionSnapshot({.trans_b = true});
}

TEST_F(QnnSnapshot_Gemm_SessionTest, Gemm_FloatA_PerChannelDQWeight_WithWeightQ_WeightOnly) {
  RunGemmQDQWeightOnlySessionSnapshot({.with_weight_q = true});
}

TEST_F(QnnSnapshot_Gemm_SessionTest, Gemm_FloatA_PerChannelDQWeight_Alpha2_StaysOnCpu) {
  RunGemmQDQWeightOnlySessionSnapshot({.alpha = 2.0f});
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmFromMatMulAddNonStaticBias) {
  RunGemmMatMulAddSessionSnapshot(false);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmFromMatMulAddColumnBroadcastBias) {
  RunGemmMatMulAddSessionSnapshot(true);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB0_NoBias) {
  RunGemmQDQBlockSessionSnapshot(kLpbqTransB);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB1_NoBias) {
  RunGemmQDQBlockSessionSnapshot(kLpbqPretransposed);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransA1_TransB0) {
  RunGemmQDQBlockSessionSnapshot(kLpbqTransA);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransA1_TransB1) {
  RunGemmQDQBlockSessionSnapshot(kLpbqTransAAndB);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB0_WithBias) {
  RunGemmQDQBlockSessionSnapshot(kLpbqBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB1_WithBias) {
  RunGemmQDQBlockSessionSnapshot(kLpbqPretransposedBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB0_WithRank2Bias) {
  RunGemmQDQBlockSessionSnapshot(kLpbqRank2Bias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB0_WithRank2PerChannelBias) {
  RunGemmQDQBlockSessionSnapshot(kLpbqRank2ChannelBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int4_TransB0_MultiBlock) {
  RunGemmQDQBlockSessionSnapshot(kLpbqMultiple);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16Int8Weight_UsesBQFullyConnected) {
  RunGemmQDQBlockSessionSnapshot(kLpbqInt8Fallback);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmLPBQ_U16UInt4Weight_UsesBQFullyConnected) {
  RunGemmQDQBlockSessionSnapshot(kLpbqUint4Fallback);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmMatMulAddFusion_U16Act_U8Weight_WithRelu) {
  RunGemmQDQMatMulAddSessionSnapshot<uint8_t>();
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmMatMulAddFusion_U16Act_S16Weight_WithRelu) {
  RunGemmQDQMatMulAddSessionSnapshot<int16_t>();
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_TransB0_1DBias) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeStaticBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_TransB1_NotAbsorbed) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeTransB);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_NativeBias_NotAbsorbed) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeNativeBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQDirectFcCompatibleNativeBiasNotAbsorbed) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeNativeRowBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_DynamicQDQBias_NotAbsorbed) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeDynamicBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_OverridableQDQBias_NotAbsorbed) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeOverridableBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_TransA1_NotAbsorbed) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeTransA);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_IncompatibleBiasBroadcast_NotAbsorbed_ColumnBias) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeColumnBias);
}

TEST_F(QnnSnapshot_Gemm_SessionTest, GemmReshapeQ_Direct_IncompatibleBiasBroadcast_NotAbsorbed_UnitBias) {
  RunGemmQDQReshapeSessionSnapshot(kReshapeUnitBias);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
