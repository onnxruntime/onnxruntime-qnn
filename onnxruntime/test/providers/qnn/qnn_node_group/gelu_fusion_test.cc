// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/qnn_node_group/gelu_test_models.h"
#include "test/unittest_util/qdq_test_utils.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

using gelu_test::BuildGeluPattern1TestCase;
using gelu_test::BuildGeluPattern2TestCase;
using gelu_test::BuildGeluPattern3TestCase;
using gelu_test::BuildGeluPattern4TestCase;
using gelu_test::BuildQDQGeluPattern1TestCase;
using gelu_test::BuildQDQGeluPattern2TestCase;
using gelu_test::BuildQDQGeluPattern3TestCase;
using gelu_test::BuildQDQGeluPattern4TestCase;
using gelu_test::BuildQDQGeluPatternWithInternalQDQ;
using gelu_test::BuildQDQGeluPatternWithWrongSkipConnection;

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

namespace {

void ResetQnnGraphDir(const std::filesystem::path& json_qnn_graph_dir) {
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
}

ProviderOptions GetProviderOptions() {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  return provider_options;
}

}  // namespace

// Test GELU Pattern 1 with float32 model (for baseline comparison)
TEST_F(QnnHTPBackendTests, GeluFusionPattern1_Float32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern1_Float32";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern1TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern1TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 2 with float32 model (for baseline comparison)
TEST_F(QnnHTPBackendTests, GeluFusionPattern2_Float32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern2_Float32";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern2TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern2TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 3 (ErfMul Pattern) with float32 model
TEST_F(QnnHTPBackendTests, GeluFusionPattern3_Float32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern3_Float32";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern3TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern3TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 4 (0.5 on first Mul, root on final Mul) with float32 model
TEST_F(QnnHTPBackendTests, GeluFusionPattern4_Float32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern4_Float32";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern4TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern4TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 1 with larger input shape
TEST_F(QnnHTPBackendTests, GeluFusionPattern1_LargeInput) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern1_LargeInput";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 128, 768}, false, -1.5f, 1.5f);

  RunQnnModelTest(BuildGeluPattern1TestCase(input_def),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(2e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 2 with larger input shape
TEST_F(QnnHTPBackendTests, GeluFusionPattern2_LargeInput) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern2_LargeInput";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 128, 768}, false, -1.5f, 1.5f);

  RunQnnModelTest(BuildGeluPattern2TestCase(input_def),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(2e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 1 with 3D input
TEST_F(QnnHTPBackendTests, GeluFusionPattern1_3D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 16, 32}, false, -1.0f, 1.0f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern1_3D";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern1TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern1TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 2 with 3D input
TEST_F(QnnHTPBackendTests, GeluFusionPattern2_3D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 16, 32}, false, -1.0f, 1.0f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern2_3D";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern2TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern2TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 1 with 2D input (typical for linear layers)
TEST_F(QnnHTPBackendTests, GeluFusionPattern1_2D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({32, 512}, false, -1.5f, 1.5f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern1_2D";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern1TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern1TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 2 with 2D input (typical for linear layers)
TEST_F(QnnHTPBackendTests, GeluFusionPattern2_2D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({32, 512}, false, -1.5f, 1.5f);

  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern2_2D";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Test with Div
  RunQnnModelTest(BuildGeluPattern2TestCase(input_def, false),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  // Test with Mul (Div replaced by Mul)
  ResetQnnGraphDir(json_qnn_graph_dir);
  RunQnnModelTest(BuildGeluPattern2TestCase(input_def, true),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(6e-3f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 1 with QDQ
TEST_F(QnnHTPBackendTests, GeluFusionPattern1_QDQ_U8) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern1_QDQ_U8";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -10.0f, 10.0f);

  TestQDQModelAccuracy(BuildGeluPattern1TestCase(input_def, false),
                       BuildQDQGeluPattern1TestCase<uint8_t>(input_def, false),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  ResetQnnGraphDir(json_qnn_graph_dir);

  TestQDQModelAccuracy(BuildGeluPattern1TestCase(input_def, true),
                       BuildQDQGeluPattern1TestCase<uint8_t>(input_def, true),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 2 with QDQ
TEST_F(QnnHTPBackendTests, GeluFusionPattern2_QDQ_U8) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern2_QDQ_U8";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -10.0f, 10.0f);

  TestQDQModelAccuracy(BuildGeluPattern2TestCase(input_def, false),
                       BuildQDQGeluPattern2TestCase<uint8_t>(input_def, false),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  ResetQnnGraphDir(json_qnn_graph_dir);

  TestQDQModelAccuracy(BuildGeluPattern2TestCase(input_def, true),
                       BuildQDQGeluPattern2TestCase<uint8_t>(input_def, true),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 3 with QDQ
TEST_F(QnnHTPBackendTests, GeluFusionPattern3_QDQ_U8) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern3_QDQ_U8";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -10.0f, 10.0f);

  TestQDQModelAccuracy(BuildGeluPattern3TestCase(input_def, false),
                       BuildQDQGeluPattern3TestCase<uint8_t>(input_def, false),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  ResetQnnGraphDir(json_qnn_graph_dir);

  TestQDQModelAccuracy(BuildGeluPattern3TestCase(input_def, true),
                       BuildQDQGeluPattern3TestCase<uint8_t>(input_def, true),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Test GELU Pattern 4 with QDQ
TEST_F(QnnHTPBackendTests, GeluFusionPattern4_QDQ_U8) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern4_QDQ_U8";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -10.0f, 10.0f);

  TestQDQModelAccuracy(BuildGeluPattern4TestCase(input_def, false),
                       BuildQDQGeluPattern4TestCase<uint8_t>(input_def, false),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");

  ResetQnnGraphDir(json_qnn_graph_dir);

  TestQDQModelAccuracy(BuildGeluPattern4TestCase(input_def, true),
                       BuildQDQGeluPattern4TestCase<uint8_t>(input_def, true),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

// Negative test: GELU Pattern with internal QDQ nodes should NOT fuse
// Helper function to build QDQ GELU Pattern with internal QDQ (around Erf)

TEST_F(QnnHTPBackendTests, GeluFusionPattern_QDQ_InternalQDQ_ShouldNotFuse) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern_QDQ_InternalQDQ";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -10.0f, 10.0f);

  // This pattern has internal QDQ nodes around Erf, so fusion should be rejected.
  // Expected: Individual nodes are assigned to QNN EP, but NOT fused as a GELU.
  TestQDQModelAccuracy(BuildGeluPattern1TestCase(input_def, false),
                       BuildQDQGeluPatternWithInternalQDQ<uint8_t>(input_def),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::Some);

  // Verify that NO fused GELU op was created (count = 0)
  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu", 0);
}

// Negative test: GELU Pattern with incorrect skip connection topology should NOT fuse
// Helper function to build QDQ GELU Pattern with wrong skip connection

TEST_F(QnnHTPBackendTests, GeluFusionPattern_QDQ_WrongSkipConnection_ShouldNotFuse) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "GeluFusionPattern_QDQ_WrongSkip";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -10.0f, 10.0f);

  // This pattern has correct QDQ placement but wrong skip connection topology.
  // The skip connection uses div_out instead of the original input.
  // Expected: Individual nodes are assigned to QNN EP, but NOT fused as a GELU.
  TestQDQModelAccuracy(BuildGeluPattern1TestCase(input_def, false),
                       BuildQDQGeluPatternWithWrongSkipConnection<uint8_t>(input_def),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::Some);

  // Verify that NO fused GELU op was created (count = 0)
  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu", 0);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
