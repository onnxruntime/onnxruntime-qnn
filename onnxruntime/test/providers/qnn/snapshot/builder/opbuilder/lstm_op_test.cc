// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_htp_graph_configs.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lstm/lstm_utils.h"

namespace onnxruntime::test {
namespace {

class QnnSnapshot_LSTM_OpBuilderTest : public ::testing::Test {};

void RunLSTMFp16Snapshot(const LSTMSpec& spec) {
  // Finish real ORT model/data construction before installing the mock API.
  // This owner stays alive through initializer adaptation and graph emission.
  ModelTestBuilder model;
  BuildLSTMFp16Model(spec)(model);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  OpBuilderTestContext ctx;
  auto node = MakeLSTMNode(model, spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  SetupMockInitRegistryStubs(ctx);

  qnn::ModelSettings settings{};
  settings.enable_htp_monolithic_lstm = spec.monolithic;
  qnn::HtpGraphConfigs_t graph_settings{};
  graph_settings.enable_htp_monolithic_lstm = spec.monolithic;
  // The production custom-config owner outlives CreateQnnGraph and wrapper.
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> configs(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, graph_settings, configs);
  const QnnGraph_Config_t** graph_configs = configs.GetQnnConfigs();
  size_t monolithic_configs = 0;
  if (graph_configs != nullptr) {
    for (size_t i = 0; graph_configs[i] != nullptr; ++i) {
      if (graph_configs[i]->option != QNN_GRAPH_CONFIG_OPTION_CUSTOM) continue;
      const auto* custom = static_cast<const QnnHtpGraph_CustomConfig_t*>(graph_configs[i]->customConfig);
      ASSERT_NE(custom, nullptr);
      if (custom->option == QNN_HTP_GRAPH_CONFIG_OPTION_MONOLITHIC_LSTM) {
        EXPECT_TRUE(custom->monolithicLstm);
        ++monolithic_configs;
      }
    }
  }
  ASSERT_EQ(monolithic_configs, spec.monolithic ? 1u : 0u);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, MakeLSTMInputNames(spec),
                                            MakeLSTMOutputNames(spec), settings, graph_configs);
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("LSTM");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_NO_FATAL_FAILURE(AssertLSTMInitializerBuffers(*wrapper, model));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE(AssertLSTMGraph(graph, spec, 1));
  ASSERT_NO_FATAL_FAILURE(AssertLSTMDefaultBuffers(*wrapper, graph, spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/lstm");
}

}  // namespace

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_forward) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_forward"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_reverse) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_reverse"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_B) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_H) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_C) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_all_initializer) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_only) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_h_only) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_c_only) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_forward_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_reverse_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_OpBuilderTest, LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMFp16Snapshot(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

}  // namespace onnxruntime::test

#endif
