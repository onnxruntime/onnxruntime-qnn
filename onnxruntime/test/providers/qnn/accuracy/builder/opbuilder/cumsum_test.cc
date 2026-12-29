// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Accuracy and full-assignment tests for CumSum focused graph contracts.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/test_support/builder/opbuilder/cumsum/cumsum_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

ProviderOptions MakeCumSumProviderOptions([[maybe_unused]] const CumSumSpec& spec) {
  ProviderOptions options;
  options["backend_type"] = "htp";
  options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  // Only the legacy F32 cases select this simulator SoC explicitly.
  if (spec.data_type == CumSumDataType::Float) {
    options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
  }
#endif
  return options;
}

void RunCumSumAccuracy(const CumSumSpec& spec) {
  ProviderOptions options = MakeCumSumProviderOptions(spec);
  QnnScopedTempDir staging;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : staging.path();
  const auto previous_write_times = GetQnnGraphDumpWriteTimes(directory);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::optional<QuantParams<uint8_t>> output_qparams;
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphDump(directory, graph, previous_write_times));
    AssertCumSumGraph(graph, spec, output_qparams);
  };
  if (spec.data_type == CumSumDataType::Float) {
    RunQnnModelTest(BuildCumSumFp32Model(spec), options, /*opset_version=*/17,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(2e-3f), &checker});
    return;
  }
  TestQDQModelAccuracy(BuildCumSumFp32Model(spec), BuildCumSumQDQU8Model(spec, &output_qparams),
                       options, /*opset_version=*/17, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

}  // namespace

class QnnAcc_CumSum_AccuracyTest : public ::testing::TestWithParam<CumSumSpec> {};

TEST_P(QnnAcc_CumSum_AccuracyTest, Case) {
  RunCumSumAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_CumSum_AccuracyTest, ::testing::ValuesIn(kCumSumSpecs),
    [](const ::testing::TestParamInfo<CumSumSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
