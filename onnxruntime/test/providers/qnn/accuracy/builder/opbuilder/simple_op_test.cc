// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <string>
#include <functional>
#include <optional>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

namespace onnxruntime {
namespace test {

class QnnAcc_SimpleOp_Accuracy_SumTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<SimpleSumSpec> {};

TEST_P(QnnAcc_SimpleOp_Accuracy_SumTest, Case) {
  const auto& spec = GetParam();
  auto options = MakeSumProviderOptions();
  QnnScopedTempDir staging;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : staging.path();
  const auto previous_write_times = GetQnnGraphDumpWriteTimes(directory);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::optional<QuantParams<uint8_t>> output_u8;
  std::optional<QuantParams<uint16_t>> output_u16;
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphDump(directory, graph, previous_write_times));
    if (spec.uint16)
      AssertSumGraph(graph, spec, output_u16);
    else
      AssertSumGraph(graph, spec, output_u8);
  };
  if (spec.uint16) {
    TestQDQModelAccuracy(BuildSumFp32Model(spec), BuildSumQDQModel<uint16_t>(spec, &output_u16),
                         options, spec.opset, ExpectedEPNodeAssignment::All, QDQTolerance(),
                         OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
  } else {
    TestQDQModelAccuracy(BuildSumFp32Model(spec), BuildSumQDQModel<uint8_t>(spec, &output_u8),
                         options, spec.opset, ExpectedEPNodeAssignment::All, QDQTolerance(),
                         OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_SimpleOp_Accuracy_SumTest, ::testing::ValuesIn(kSimpleSumSpecs),
    [](const ::testing::TestParamInfo<SimpleSumSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
