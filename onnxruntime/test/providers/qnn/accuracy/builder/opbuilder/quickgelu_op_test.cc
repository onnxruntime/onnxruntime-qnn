// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <functional>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/quickgelu/swish_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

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
void RunSwishFp16Accuracy(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_g04_accuracy_", diagnostics));
  TestFp16ModelAccuracy(BuildSwishFp32Model(spec), BuildSwishFp16Model(spec), options, spec.opset,
                        ExpectedEPNodeAssignment::All, 0.01f);
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  dump.AssertCurrentGraph([&](const nlohmann::json& graph) { AssertSwishGraph(graph, spec); });
}
void RunSwishQDQU16Accuracy(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_g04_accuracy_", diagnostics));
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { dump.AssertCurrentGraph([&](const nlohmann::json& graph) { AssertSwishGraph(graph, spec); }); };
  TestQDQModelAccuracy(BuildSwishFp32Model(spec), BuildSwishQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunSwishQDQU8Accuracy(const SwishSpec& spec) {
  auto options = MakeSwishProviderOptions(spec);
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_g04_accuracy_", diagnostics));
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { dump.AssertCurrentGraph([&](const nlohmann::json& graph) { AssertSwishGraph(graph, spec); }); };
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
#endif
