// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/qnn_node_group/gelu_test_models.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

using gelu_test::BuildTanhGeluSharedForwardIntermediateTestCase;
using gelu_test::BuildTanhGeluSharedIntermediateTestCase;
using gelu_test::BuildTanhGeluTestCase;
using gelu_test::BuildTanhGeluTestCaseFp16;
using gelu_test::BuildTanhGeluTestCaseSwappedInputs;
using gelu_test::BuildTanhGeluWrongCoeffTestCase;

namespace {

ProviderOptions GetProviderOptions() {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  return provider_options;
}

// Runs a positive fusion test: verifies fusion fires (one Gelu in the QNN graph)
// and that QNN output matches CPU EP within abs_err.
void RunTanhGeluFusionTest(const std::string& test_name,
                           const GetTestModelFn& build_fn,
                           float abs_err) {
  const std::filesystem::path json_qnn_graph_dir = test_name;
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(build_fn,
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(abs_err)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Gelu");
}

}  // namespace

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
// ---- Positive tests --------------------------------------------------------

// 4D input: typical batch * channel * H * W layout.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_Float32_4D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTanhGeluFusionTest("TanhGeluFusion_Float32_4D",
                        BuildTanhGeluTestCase(TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f)),
                        6e-3f);
}

// 3D input: typical transformer hidden-size shape {batch, seq, hidden}.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_Float32_3D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTanhGeluFusionTest("TanhGeluFusion_Float32_3D",
                        BuildTanhGeluTestCase(TestInputDef<float>({1, 128, 768}, false, -1.5f, 1.5f)),
                        2e-3f);
}

// 2D input: typical post-flatten shape in a linear layer.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_Float32_2D) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTanhGeluFusionTest("TanhGeluFusion_Float32_2D",
                        BuildTanhGeluTestCase(TestInputDef<float>({32, 512}, false, -1.5f, 1.5f)),
                        6e-3f);
}

// Commutative-input-ordering test:
//   add_inner  = Add(0.044715*x³, x)   — cubic arm in slot 0  → exercises `for i` in TryMatchCubicSubtree
//   mul_x3     = Mul(x, x²)            — x in slot 0          → exercises `for j` inside TryMatchCubicSubtree
TEST_F(QnnHTPBackendTests, TanhGeluFusion_Float32_SwappedInputs) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTanhGeluFusionTest("TanhGeluFusion_Float32_SwappedInputs",
                        BuildTanhGeluTestCaseSwappedInputs(TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f)),
                        6e-3f);
}

// fp16 test: scalar constants are FLOAT16 initializers.
// GetScalarConstantValue handles FLOAT16 via Ort::Float16_t::ToFloat(), so fusion must fire.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_Float16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTanhGeluFusionTest("TanhGeluFusion_Float16",
                        BuildTanhGeluTestCaseFp16(TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f)),
                        6e-3f);
}

// Peak substitution error: input range [-3, 3] covers |x|≈2 where the divergence between the
// tanh approximation and the exact-erf GELU is largest (~4.7e-4). Verifies the fused QNN GELU
// output still matches CPU tanh-GELU within the documented tolerance.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_Float32_PeakSubstitutionError) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTanhGeluFusionTest("TanhGeluFusion_Float32_PeakSubstitutionError",
                        BuildTanhGeluTestCase(TestInputDef<float>({1, 2, 3, 4}, false, -3.0f, 3.0f)),
                        6e-3f);
}

// ---- Negative tests --------------------------------------------------------
// Fusion is rejected but Mul/Add/Tanh are individually supported on HTP, so
// individual ops still run on QNN EP → ExpectedEPNodeAssignment::Some.

// Wrong cubic coefficient (0.1 instead of 0.044715) — matcher must reject.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_WrongCoeff_ShouldNotFuse) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  GetTestModelFn bad_model = BuildTanhGeluWrongCoeffTestCase(input_def);

  RunQnnModelTest(bad_model,
                  GetProviderOptions(),
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::Some, ElementwiseAbsoluteVerifier(6e-3f)});
}

// Shared backward intermediate: x² is also consumed by an extra Relu outside the pattern.
// HasSingleOutputConsumer rejects it, so the matcher must reject the full pattern.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_SharedIntermediate_ShouldNotFuse) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  GetTestModelFn shared_model = BuildTanhGeluSharedIntermediateTestCase(input_def);

  RunQnnModelTest(shared_model,
                  GetProviderOptions(),
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::Some, ElementwiseAbsoluteVerifier(6e-3f)});
}

// Shared forward intermediate: add_one_out has a second consumer (an extra Relu) outside the pattern.
// GetOnlyChildOfOutput rejects multi-consumer outputs, so the forward walk fails.
TEST_F(QnnHTPBackendTests, TanhGeluFusion_SharedForwardIntermediate_ShouldNotFuse) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  auto input_def = TestInputDef<float>({1, 2, 3, 4}, false, -1.0f, 1.0f);

  GetTestModelFn forward_shared_model = BuildTanhGeluSharedForwardIntermediateTestCase(input_def);

  RunQnnModelTest(forward_shared_model,
                  GetProviderOptions(),
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::Some, ElementwiseAbsoluteVerifier(6e-3f)});
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
