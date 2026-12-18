// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <string>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

namespace onnxruntime {
namespace test {

class QnnAcc_SimpleOp_Accuracy_SumTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<SimpleSumSpec> {};

TEST_P(QnnAcc_SimpleOp_Accuracy_SumTest, Case) {
  const auto& spec = GetParam();
  const auto options = MakeSumProviderOptions();
  if (spec.uint16) {
    TestQDQModelAccuracy(BuildSumFp32Model(spec), BuildSumQDQModel<uint16_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  } else {
    TestQDQModelAccuracy(BuildSumFp32Model(spec), BuildSumQDQModel<uint8_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_SimpleOp_Accuracy_SumTest, ::testing::ValuesIn(kSimpleSumSpecs),
    [](const ::testing::TestParamInfo<SimpleSumSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    +(defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/add_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sub_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/mul_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/div_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/pow_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Each numerical fallback retains its partner's structural checks.
template <typename Run, typename Check>
void RunAccuracyWithQnnGraphAssertions(ProviderOptions options, Run run, Check check) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  const auto temp = std::filesystem::temp_directory_path() /
                    ("qnn_accuracy_" + std::string(info->test_suite_name()) + "." + info->name());
  std::error_code ec;
  std::filesystem::remove_all(temp, ec);
  ASSERT_TRUE(std::filesystem::create_directories(temp, ec)) << ec.message();
  const auto cleanup = gsl::finally([&] { std::filesystem::remove_all(temp, ec); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = temp.string();
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temp;
  ASSERT_NO_FATAL_FAILURE(run(options));
  if (::testing::Test::HasFailure()) return;
  nlohmann::json graph;
  ASSERT_NO_FATAL_FAILURE(ReadQnnGraphDump(directory, graph));
  ASSERT_NO_FATAL_FAILURE(check(graph));
}

}  // namespace

class QnnAcc_Add_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<AddSpec> {};

TEST_P(QnnAcc_Add_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakeAddProviderOptions(spec);
#if defined(_WIN32)
  if (mode == "fp64") {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
#endif
  if (mode == "fp64") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  } else if (mode == "u16" || mode == "convert_u16") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  }
  const auto f32 = BuildAddReferenceModel(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "fp64") {
      RunQnnModelTest(f32, qnn_options, spec.opset,
                      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3)});
    } else if (mode == "u16" || mode == "convert_u16" || mode == "mixed_inputs" || mode == "mixed_output") {
      TestQDQModelAccuracy(f32, BuildAddQDQModel<uint16_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else {
      TestQDQModelAccuracy(f32, BuildAddQDQModel<uint8_t>(spec), qnn_options, spec.opset,
                           mode == "mixed_signed" ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All);
    } }, [&spec](const nlohmann::json& graph) { AssertAddGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Add_AccuracyTest, ::testing::ValuesIn(kAddSpecs),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

class QnnAcc_Sub_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<SubSpec> {};

TEST_P(QnnAcc_Sub_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakeSubProviderOptions(spec);
  if (mode == "u16" || mode == "mixed_inputs" || mode == "mixed_output") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  }
  const auto f32 = BuildSubFp32Model(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "u16" || mode == "convert_u16" || mode == "mixed_inputs" || mode == "mixed_output") {
      TestQDQModelAccuracy(f32, BuildSubQDQModel<uint16_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else {
      TestQDQModelAccuracy(f32, BuildSubQDQModel<uint8_t>(spec), qnn_options, spec.opset,
                           mode == "mixed_signed" ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All);
    } }, [&spec](const nlohmann::json& graph) { AssertSubGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Sub_AccuracyTest, ::testing::ValuesIn(kSubSpecs),
    [](const ::testing::TestParamInfo<SubSpec>& i) { return std::string(i.param.name); });

class QnnAcc_Mul_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<MulSpec> {};

TEST_P(QnnAcc_Mul_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakeMulProviderOptions(spec);
  if (mode == "u16" || mode == "mixed_inputs" || mode == "mixed_output") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  }
  const auto f32 = BuildMulFp32Model(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "u16" || mode == "convert_u16" || mode == "mixed_inputs" || mode == "mixed_output") {
      TestQDQModelAccuracy(f32, BuildMulQDQModel<uint16_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else {
      TestQDQModelAccuracy(f32, BuildMulQDQModel<uint8_t>(spec), qnn_options, spec.opset,
                           mode == "mixed_signed" ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All);
    } }, [&spec](const nlohmann::json& graph) { AssertMulGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Mul_AccuracyTest, ::testing::ValuesIn(kMulSpecs),
    [](const ::testing::TestParamInfo<MulSpec>& i) { return std::string(i.param.name); });

class QnnAcc_Div_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<DivSpec> {};

TEST_P(QnnAcc_Div_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakeDivProviderOptions(spec);
  if (mode == "u16" || mode == "mixed_inputs" || mode == "mixed_output") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  }
  const auto f32 = BuildDivFp32Model(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "u16" || mode == "convert_u16" || mode == "mixed_inputs" || mode == "mixed_output") {
      TestQDQModelAccuracy(f32, BuildDivQDQModel<uint16_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else {
      TestQDQModelAccuracy(f32, BuildDivQDQModel<uint8_t>(spec), qnn_options, spec.opset,
                           mode == "mixed_signed" ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All);
    } }, [&spec](const nlohmann::json& graph) { AssertDivGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Div_AccuracyTest, ::testing::ValuesIn(kDivSpecs),
    [](const ::testing::TestParamInfo<DivSpec>& i) { return std::string(i.param.name); });

class QnnAcc_Pow_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<PowSpec> {};

TEST_P(QnnAcc_Pow_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakePowProviderOptions(spec);
  // Preserve the legacy simulator skip; no Linux golden lacks a qualified numerical partner.
  QNN_SKIP_TEST_ON_LINUX("Output value mismatch");
  if (mode == "u16" || mode == "mixed_inputs" || mode == "mixed_output") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  }
  const auto f32 = BuildPowFp32Model(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "u16" || mode == "convert_u16" || mode == "mixed_inputs" || mode == "mixed_output") {
      TestQDQModelAccuracy(f32, BuildPowQDQModel<uint16_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else {
      TestQDQModelAccuracy(f32, BuildPowQDQModel<uint8_t>(spec), qnn_options, spec.opset,
                           mode == "mixed_signed" ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All);
    } }, [&spec](const nlohmann::json& graph) { AssertPowGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Pow_AccuracyTest, ::testing::ValuesIn(kPowSpecs),
    [](const ::testing::TestParamInfo<PowSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
