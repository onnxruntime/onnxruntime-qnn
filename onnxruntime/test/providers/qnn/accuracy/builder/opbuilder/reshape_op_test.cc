// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_graph_assertions.h"

namespace onnxruntime {
namespace test {
namespace {

void RunFlattenQDQU8GraphIOAccuracy(const FlattenSpec& s) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Preserve the general legacy helper's broad ARM64 V68 skip before staging
  // any files. This is policy parity, not a claimed U8 hardware restriction.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  QnnScopedTempDir staging;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : staging.path();
  const auto previous_write_times = GetQnnGraphDumpWriteTimes(directory);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphDump(directory, graph, previous_write_times));
    AssertFlattenGraph(graph, s, "X", "Y");
  };
  auto build = [&s](ModelTestBuilder& builder) { BuildFlattenQDQU8GraphIOModel(builder, s); };
  RunQnnModelTest(build, options, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{}, &checker});
}

}  // namespace

class QnnAcc_Flatten_AccuracyTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<FlattenSpec> {};

TEST_P(QnnAcc_Flatten_AccuracyTest, Case) {
  const auto& s = GetParam();
  if (s.profile == FlattenProfile::QdqU8GraphIO) {
    RunFlattenQDQU8GraphIOAccuracy(s);
    return;
  }
  const auto attrs = MakeFlattenAttributes(s);
  ProviderOptions options{{"backend_type", "htp"}};
  QnnScopedTempDir staging;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : staging.path();
  const auto previous_write_times = GetQnnGraphDumpWriteTimes(directory);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphDump(directory, graph, previous_write_times));
    AssertFlattenGraph(graph, s);
  };
  if (s.profile == FlattenProfile::Int32) {
    const auto count = std::accumulate(s.input_shape.begin(), s.input_shape.end(), int64_t{1}, std::multiplies<>{});
    std::vector<int32_t> values(static_cast<size_t>(count));
    std::iota(values.begin(), values.end(), 0);
    RunQnnModelTest(BuildOpTestCase<int32_t>("flatten_node", "Flatten",
                                             {TestInputDef<int32_t>(s.input_shape, false, values)}, {}, attrs),
                    options, 13, EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{}, &checker});
    return;
  }
  const auto input = MakeFlattenInput(s);
  auto float_model = BuildOpTestCase<float>("flatten_node", "Flatten", {input}, {}, attrs);
  options["offload_graph_io_quantization"] = "0";
  if (s.profile == FlattenProfile::QdqU16) {
    TestQDQModelAccuracy(float_model,
                         BuildFlattenQDQModel<uint16_t>(s, input),
                         options, 13, ExpectedEPNodeAssignment::All, QDQTolerance(),
                         OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
  } else {
    TestQDQModelAccuracy(float_model,
                         BuildFlattenQDQModel<uint8_t>(s, input),
                         options, 13, ExpectedEPNodeAssignment::All, QDQTolerance(),
                         OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Flatten_AccuracyTest, ::testing::ValuesIn(MakeFlattenHtpSpecs()),
    [](const ::testing::TestParamInfo<FlattenSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build on legacy HTP platforms
