// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lstm/lstm_utils.h"

namespace onnxruntime::test {
namespace {

class QnnSnapshot_LSTM_SessionTest : public QnnHTPBackendTests {};

std::vector<QuantParams<uint8_t>> MakeLSTMOutputQuantParams(const LSTMSpec& spec) {
  // Match TestQDQModelAccuracy's native CPU FP32 reference, including the
  // single per-model generator and present-output order. No QNN inference.
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildLSTMFp32Model(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "lstm_session_fp32_reference", model->builder.feeds_, outputs);
  EXPECT_EQ(outputs.size(), MakeLSTMOutputNames(spec).size());
  if (::testing::Test::HasFailure()) return {};
  std::vector<QuantParams<uint8_t>> params;
  for (const auto& output : outputs) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    EXPECT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    if (::testing::Test::HasFailure()) return {};
    params.push_back(GetDataQuantParams<uint8_t>(
        gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
  }
  return params;
}

void RunLSTMQDQU8SessionSnapshot(const LSTMSpec& spec) {
  auto options = MakeLSTMProviderOptions(spec);
  if (IsLSTMUnsupportedLinuxHtpArchitecture()) {
    GTEST_SKIP() << "LSTM preserves the legacy HTP <= V68 inference restriction on Linux x86_64; cached HTP architecture="
                 << static_cast<int>(QnnHTPBackendTests::GetPlatformAttributes().htp_arch);
  }
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  const auto output_params = MakeLSTMOutputQuantParams(spec);
  ASSERT_EQ(output_params.size(), MakeLSTMOutputNames(spec).size());
  auto build = [spec, params = output_params](ModelTestBuilder& model) mutable {
    BuildLSTMQDQU8Model(spec)(model, params);
  };
  auto check = [spec, output_params](const nlohmann::json& graph) {
    // The maintained Session helper verifies exactly one actual dump before
    // this callback; independent Q/DQ nodes require real ORT partitioning.
    AssertLSTMGraph(graph, spec, 1, output_params);
  };
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/lstm", check);
}

}  // namespace

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_forward) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_forward"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_reverse) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_reverse"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_B) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_H) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_C) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_all_initializer) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_only) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_h_only) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_c_only) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_forward_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_reverse_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnSnapshot_LSTM_SessionTest, LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMQDQU8SessionSnapshot(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

}  // namespace onnxruntime::test

#endif
