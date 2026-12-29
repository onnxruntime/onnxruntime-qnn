// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lstm/lstm_utils.h"

namespace onnxruntime::test {
namespace {

class QnnAcc_LSTM_AccuracyTest : public QnnHTPBackendTests {};

using LSTMGraphDumpTimes = std::unordered_map<std::string, std::filesystem::file_time_type>;

LSTMGraphDumpTimes GetLSTMGraphDumpTimes(const std::filesystem::path& directory) {
  LSTMGraphDumpTimes times;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.find("_tensor_log") == std::string::npos) {
      times.emplace(name, entry.last_write_time());
    }
  }
  return times;
}

nlohmann::json GetLSTMGraphDump(const std::filesystem::path& directory,
                                const LSTMGraphDumpTimes& previous, size_t& partition_count) {
  std::vector<std::filesystem::path> dumps;
  for (const auto& [name, time] : GetLSTMGraphDumpTimes(directory)) {
    const auto old = previous.find(name);
    if (old == previous.end() || old->second != time) dumps.push_back(directory / name);
  }
  partition_count = dumps.size();
  EXPECT_EQ(partition_count, 1u) << "Expected one current LSTM QNN partition in " << directory;
  if (partition_count != 1) return {};
  std::ifstream stream(dumps.front());
  EXPECT_TRUE(stream.is_open());
  if (!stream.is_open()) return {};
  nlohmann::json graph;
  stream >> graph;
  return graph;
}

// Accuracy-only capture ownership. Preserve requested diagnostic dumps and
// discard only the temporary directory created by this owner. Existing dumps
// are timestamped so they cannot count as current partition evidence.
struct LSTMAccuracyGraphCapture {
  std::filesystem::path temporary;
  std::filesystem::path directory;
  LSTMGraphDumpTimes previous;

  LSTMAccuracyGraphCapture() {
    const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    temporary = std::filesystem::temp_directory_path() / ("qnn_lstm_accuracy_" + slot);
    if (!std::filesystem::create_directory(temporary)) {
      throw std::runtime_error("Cannot create LSTM graph capture directory");
    }
    directory = QNNTestEnvironment::GetInstance().dump_json()
                    ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                    : temporary;
    previous = GetLSTMGraphDumpTimes(directory);
  }

  ~LSTMAccuracyGraphCapture() {
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
  }
};

void RunLSTMQDQU8Accuracy(const LSTMSpec& spec) {
  auto options = MakeLSTMProviderOptions(spec);
  if (IsLSTMUnsupportedLinuxHtpArchitecture()) {
    GTEST_SKIP() << "LSTM preserves the legacy HTP <= V68 inference restriction on Linux x86_64; cached HTP architecture="
                 << static_cast<int>(QnnHTPBackendTests::GetPlatformAttributes().htp_arch);
  }
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  LSTMAccuracyGraphCapture capture;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = capture.directory.string();
  std::vector<QuantParams<uint8_t>> output_params;
  // Retain the native three-run helper and its assignment/tolerance/skip
  // defaults. Observe the CPU-derived params passed to the actual QDQ model.
  TestQDQModelAccuracy(BuildLSTMFp32Model(spec), BuildLSTMQDQU8Model(spec, &output_params),
                       options, spec.opset, ExpectedEPNodeAssignment::All, QDQTolerance(spec.tolerance));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  size_t partitions = 0;
  const auto graph = GetLSTMGraphDump(capture.directory, capture.previous, partitions);
  ASSERT_EQ(partitions, 1u);
  ASSERT_NO_FATAL_FAILURE(AssertLSTMGraph(graph, spec, partitions, output_params));
}

void RunLSTMFp16Accuracy(const LSTMSpec& spec) {
  auto options = MakeLSTMProviderOptions(spec);
  if (IsLSTMUnsupportedLinuxHtpArchitecture()) {
    GTEST_SKIP() << "LSTM preserves the legacy HTP <= V68 inference restriction on Linux x86_64; cached HTP architecture="
                 << static_cast<int>(QnnHTPBackendTests::GetPlatformAttributes().htp_arch);
  }
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  LSTMAccuracyGraphCapture capture;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = capture.directory.string();
  // Same shared model emitter as direct Snapshot. Preserve the maintained
  // FP32 CPU / FP16 CPU / FP16 QNN comparison and original per-case tolerance.
  TestFp16ModelAccuracy(BuildLSTMFp32Model(spec), BuildLSTMFp16Model(spec), options,
                        spec.opset, ExpectedEPNodeAssignment::All, spec.tolerance);
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  size_t partitions = 0;
  const auto graph = GetLSTMGraphDump(capture.directory, capture.previous, partitions);
  ASSERT_EQ(partitions, 1u);
  ASSERT_NO_FATAL_FAILURE(AssertLSTMGraph(graph, spec, partitions));
}

}  // namespace

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_forward) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_forward"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_reverse) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_reverse"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_B) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_H) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_C) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_all_initializer) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_only) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_h_only) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_c_only) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_forward) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_forward"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_reverse) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_reverse"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_B) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_H) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_C) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_all_initializer) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_only) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_h_only) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_c_only) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_forward_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_reverse_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMQDQU8Accuracy(GetLSTMSpec("LSTM_QDQ_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_forward_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_forward_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_reverse_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_reverse_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_B_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_H_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_C_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_wo_P_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_all_initializer_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_h_only_monolithic_lstm"));
}

TEST_F(QnnAcc_LSTM_AccuracyTest, LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm) {
  RunLSTMFp16Accuracy(GetLSTMSpec("LSTM_Fp16_sanity_bidirectional_Y_c_only_monolithic_lstm"));
}

}  // namespace onnxruntime::test

#endif
