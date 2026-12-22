// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#include <filesystem>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/quickgelu/swish_utils.h"

namespace onnxruntime::test {
namespace {
inline GetTestQDQModelFn<uint16_t> BuildSwishQDQU16Model(const SwishSpec& spec) {
  return BuildQDQOpTestCase<uint16_t>("Swish_node", "Swish", {MakeSwishInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint8_t> BuildSwishQDQU8Model(const SwishSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Swish_node", "Swish", {MakeSwishInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestModelFn BuildSwishFp16Model(const SwishSpec& spec) {
  return BuildOpTestCase<Ort::Float16_t>("Swish_node", "Swish", {ConvertToFP16InputDef(MakeSwishInput(spec))}, {}, {}, spec.domain);
}
inline void AssertSwishDumpGraph(const std::filesystem::path& directory, const SwishSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertSwishGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
void RunSwishFp16Accuracy(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  TestFp16ModelAccuracy(BuildSwishFp32Model(spec), BuildSwishFp16Model(spec), options, spec.opset,
                        ExpectedEPNodeAssignment::All, 0.01f);
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  AssertSwishDumpGraph(directory, spec);
}
void RunSwishQDQU16Accuracy(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertSwishDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildSwishFp32Model(spec), BuildSwishQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunSwishQDQU8Accuracy(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertSwishDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildSwishFp32Model(spec), BuildSwishQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
}  // namespace
class QnnAcc_Swish_Accuracy_G04Test : public QnnHTPBackendTests {};
TEST_F(QnnAcc_Swish_Accuracy_G04Test, UnaryOp_Swish_FP16) {
  RunSwishFp16Accuracy(GetSwishSpec("UnaryOp_Swish_FP16"));
}
TEST_F(QnnAcc_Swish_Accuracy_G04Test, UnaryOp_Swish_QDQ_U8) {
  RunSwishQDQU8Accuracy(GetSwishSpec("UnaryOp_Swish_QDQ_U8"));
}
TEST_F(QnnAcc_Swish_Accuracy_G04Test, UnaryOp_Swish_QDQ_U16) {
  RunSwishQDQU16Accuracy(GetSwishSpec("UnaryOp_Swish_QDQ_U16"));
}
TEST_F(QnnAcc_Swish_Accuracy_G04Test, UnaryOp_Swish_QnnGraph) {
  RunSwishQDQU8Accuracy(GetSwishSpec("UnaryOp_Swish_QnnGraph"));
}
}  // namespace onnxruntime::test
#endif  // supported HTP platforms
#endif
