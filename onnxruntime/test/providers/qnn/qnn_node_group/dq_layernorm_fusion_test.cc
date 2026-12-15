// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__linux__)

namespace {

// Test case builder for QDQ LayerNormalization pattern.
// Tests sign mismatch between X and scale/bias (key issue the fusion addresses).
enum class BiasKind { kNone,
                      kInt32,
                      kMatched8Bit,
                      kMismatched8Bit };

// `scale_zero_point`/`bias_zero_point`, when set, override the otherwise-fixed 0 (signed) /
// 128 (unsigned) zero point used for the scale/bias encodings -- exercises FlipFixedPoint8Sign's
// offset arithmetic away from the common zero_point=0/128 case. `boundary_beta` mirrors
// `boundary_gamma` but for the bias's first/last channel. `axis` lets a caller pass an explicit
// non-negative axis (e.g. `input_rank - 1`) instead of the default `-1`. `broadcast_scale_bias`
// reshapes scale/bias from {C} to {1, 1, C} (only supported with `scale_per_channel=false`) to
// exercise a broadcastable-but-matching-rank shape instead of the exact-rank {C} shape.
GetTestModelFn BuildDQLayerNormSignFixupTestCase(bool x_signed, bool scale_signed, bool scale_per_channel,
                                                 BiasKind bias_kind = BiasKind::kInt32,
                                                 bool boundary_gamma = false,
                                                 bool boundary_beta = false,
                                                 std::optional<int32_t> scale_zero_point = std::nullopt,
                                                 std::optional<int32_t> bias_zero_point = std::nullopt,
                                                 int64_t axis = -1,
                                                 bool broadcast_scale_bias = false) {
  return [x_signed, scale_signed, scale_per_channel, bias_kind, boundary_gamma, boundary_beta,
          scale_zero_point, bias_zero_point, axis, broadcast_scale_bias](ModelTestBuilder& builder) -> void {
    constexpr int64_t N = 1;
    constexpr int64_t S = 8;
    constexpr int64_t C = 16;
    const std::vector<int64_t> scale_bias_shape =
        broadcast_scale_bias ? std::vector<int64_t>{1, 1, C} : std::vector<int64_t>{C};

    // X: quantized input, dequantized before feeding LayerNormalization.
    constexpr float kXScale = 0.02f;
    std::string x_f32_name;
    if (x_signed) {
      auto input_def = TestInputDef<int8_t>({N, S, C}, /*is_initializer=*/false,
                                            static_cast<int8_t>(-128), static_cast<int8_t>(127));
      MakeTestInput<int8_t>(builder, "input_q", input_def);
      builder.AddDequantizeLinearNode<int8_t>("dq_x", "input_q", kXScale, static_cast<int8_t>(0), "x_f32");
    } else {
      auto input_def = TestInputDef<uint8_t>({N, S, C}, /*is_initializer=*/false,
                                             static_cast<uint8_t>(0), static_cast<uint8_t>(255));
      MakeTestInput<uint8_t>(builder, "input_q", input_def);
      builder.AddDequantizeLinearNode<uint8_t>("dq_x", "input_q", kXScale, static_cast<uint8_t>(128), "x_f32");
    }
    x_f32_name = "x_f32";

    constexpr float kScaleScale = 0.01f;
    // Scale (gamma): per-channel values in [0.8, 1.2]. When `boundary_gamma` is set, the first
    // and last channel are pushed to +/-1.28 instead -- at kScaleScale=0.01 that's exactly the
    // raw-byte extremes (q=-128 signed / q=0 unsigned, q=127 signed / q=255 unsigned), so the
    // +/-128 zero-point shift in FlipFixedPoint8Sign gets exercised at both ends of the 8-bit
    // range instead of only the narrow mid-range values the other tests use.
    std::vector<float> gamma_values(static_cast<size_t>(C));
    for (int64_t i = 0; i < C; ++i) {
      gamma_values[static_cast<size_t>(i)] = 0.8f + 0.4f * (static_cast<float>(i) / static_cast<float>(C - 1));
    }
    if (boundary_gamma) {
      gamma_values.front() = -1.28f;
      gamma_values.back() = 1.27f;
    }
    if (scale_signed) {
      const int8_t zp = static_cast<int8_t>(scale_zero_point.value_or(0));
      std::vector<int8_t> q_values(static_cast<size_t>(C));
      for (int64_t i = 0; i < C; ++i) {
        q_values[static_cast<size_t>(i)] =
            static_cast<int8_t>(std::lround(gamma_values[static_cast<size_t>(i)] / kScaleScale) + zp);
      }
      builder.MakeInitializer<int8_t>("scale_q", scale_bias_shape, q_values);
      if (scale_per_channel) {
        std::vector<float> scales(static_cast<size_t>(C), kScaleScale);
        std::vector<int8_t> zps(static_cast<size_t>(C), zp);
        builder.AddDequantizeLinearNode<int8_t>("dq_scale", "scale_q", scales, zps, "scale_f32",
                                                {builder.MakeScalarAttribute("axis", static_cast<int64_t>(0))});
      } else {
        builder.AddDequantizeLinearNode<int8_t>("dq_scale", "scale_q", kScaleScale, zp, "scale_f32");
      }
    } else {
      const uint8_t zp = static_cast<uint8_t>(scale_zero_point.value_or(128));
      std::vector<uint8_t> q_values(static_cast<size_t>(C));
      for (int64_t i = 0; i < C; ++i) {
        const float shifted = gamma_values[static_cast<size_t>(i)] / kScaleScale + static_cast<float>(zp);
        q_values[static_cast<size_t>(i)] = static_cast<uint8_t>(std::lround(shifted));
      }
      builder.MakeInitializer<uint8_t>("scale_q", scale_bias_shape, q_values);
      if (scale_per_channel) {
        std::vector<float> scales(static_cast<size_t>(C), kScaleScale);
        std::vector<uint8_t> zps(static_cast<size_t>(C), zp);
        builder.AddDequantizeLinearNode<uint8_t>("dq_scale", "scale_q", scales, zps, "scale_f32",
                                                 {builder.MakeScalarAttribute("axis", static_cast<int64_t>(0))});
      } else {
        builder.AddDequantizeLinearNode<uint8_t>("dq_scale", "scale_q", kScaleScale, zp, "scale_f32");
      }
    }

    // Bias (beta): values in [0, 0.5].
    //   kNone: no bias input at all.
    //   kInt32: plain SFIXED_POINT_32-style quantized bias via DequantizeLinear from int32,
    //           matching what real QDQ tooling emits for LayerNorm bias.
    //   kMatched8Bit / kMismatched8Bit: bias is 8-bit, either the same or the opposite sign as X.
    std::vector<std::string> layer_norm_inputs = {x_f32_name, "scale_f32"};
    if (bias_kind == BiasKind::kInt32) {
      std::vector<int32_t> bias_q_values(static_cast<size_t>(C));
      for (int64_t i = 0; i < C; ++i) {
        const float beta = 0.5f * (static_cast<float>(i) / static_cast<float>(C - 1));
        bias_q_values[static_cast<size_t>(i)] = static_cast<int32_t>(std::lround(beta / (kXScale * kScaleScale)));
      }
      builder.MakeInitializer<int32_t>("bias_q", {C}, bias_q_values);
      builder.AddDequantizeLinearNode<int32_t>("dq_bias", "bias_q", kXScale * kScaleScale, static_cast<int32_t>(0),
                                               "bias_f32");
      layer_norm_inputs.push_back("bias_f32");
    } else if (bias_kind == BiasKind::kMatched8Bit || bias_kind == BiasKind::kMismatched8Bit) {
      constexpr float kBiasScale = 0.01f;
      std::vector<float> beta_values(static_cast<size_t>(C));
      for (int64_t i = 0; i < C; ++i) {
        beta_values[static_cast<size_t>(i)] = 0.5f * (static_cast<float>(i) / static_cast<float>(C - 1));
      }
      // boundary_beta forces the first/last channel to the raw-byte extremes, mirroring
      // boundary_gamma's coverage of the +/-128 shift's edge cases but for the bias operand.
      if (boundary_beta) {
        beta_values.front() = -1.28f;
        beta_values.back() = 1.27f;
      }
      const bool bias_signed = (bias_kind == BiasKind::kMatched8Bit) ? x_signed : !x_signed;
      if (bias_signed) {
        const int8_t zp = static_cast<int8_t>(bias_zero_point.value_or(0));
        std::vector<int8_t> bias_q_values(static_cast<size_t>(C));
        for (int64_t i = 0; i < C; ++i) {
          bias_q_values[static_cast<size_t>(i)] =
              static_cast<int8_t>(std::lround(beta_values[static_cast<size_t>(i)] / kBiasScale) + zp);
        }
        builder.MakeInitializer<int8_t>("bias_q", scale_bias_shape, bias_q_values);
        builder.AddDequantizeLinearNode<int8_t>("dq_bias", "bias_q", kBiasScale, zp, "bias_f32");
      } else {
        const uint8_t zp = static_cast<uint8_t>(bias_zero_point.value_or(128));
        std::vector<uint8_t> bias_q_values(static_cast<size_t>(C));
        for (int64_t i = 0; i < C; ++i) {
          const float shifted = beta_values[static_cast<size_t>(i)] / kBiasScale + static_cast<float>(zp);
          bias_q_values[static_cast<size_t>(i)] = static_cast<uint8_t>(std::lround(shifted));
        }
        builder.MakeInitializer<uint8_t>("bias_q", scale_bias_shape, bias_q_values);
        builder.AddDequantizeLinearNode<uint8_t>("dq_bias", "bias_q", kBiasScale, zp, "bias_f32");
      }
      layer_norm_inputs.push_back("bias_f32");
    }

    builder.AddNode("ln", "LayerNormalization", layer_norm_inputs, {"y_f32"}, kOnnxDomain,
                    {builder.MakeScalarAttribute("axis", axis),
                     builder.MakeScalarAttribute("epsilon", 1e-5f)});

    if (x_signed) {
      builder.AddQuantizeLinearNode<int8_t>("q_y", "y_f32", 0.05f, static_cast<int8_t>(0), "output");
    } else {
      builder.AddQuantizeLinearNode<uint8_t>("q_y", "y_f32", 0.05f, static_cast<uint8_t>(128), "output");
    }
    builder.MakeOutput("output");
  };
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

// Compare CPU vs QNN outputs with ±1 LSB tolerance for quantized LayerNorm.
// Tolerance accounts for benign rounding differences between CPU and HTP kernels.
void RunAndVerifyLayerNormOutput(const GetTestModelFn& build_test_case, ProviderOptions provider_options,
                                 int opset_version, ExpectedEPNodeAssignment expected_ep_assignment,
                                 int max_abs_diff = 1) {
  ModelTestBuilder helper;
  build_test_case(helper);

  const std::unordered_map<std::string, int> domain_to_version = {{"", opset_version}, {kMSDomain, 1}};
  for (const auto& [domain, version] : domain_to_version) {
    ONNX_NAMESPACE::OperatorSetIdProto* opset_id_proto = helper.model_.add_opset_import();
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  std::string model_data;
  helper.model_.SerializeToString(&model_data);

  std::vector<Ort::Value> cpu_outputs;
  InferenceModelCPU(model_data, "DQLayerNormFusion_cpu_ref", helper.feeds_, cpu_outputs);

  std::vector<Ort::Value> qnn_outputs;
  InferenceModel(model_data, "DQLayerNormFusion_qnn", provider_options, expected_ep_assignment,
                 helper.feeds_, qnn_outputs);

  ASSERT_EQ(cpu_outputs.size(), qnn_outputs.size());
  for (size_t out_idx = 0; out_idx < cpu_outputs.size(); ++out_idx) {
    auto type_info = cpu_outputs[out_idx].GetTensorTypeAndShapeInfo();
    const size_t element_count = type_info.GetElementCount();
    const auto elem_type = type_info.GetElementType();

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
      const uint8_t* expected = cpu_outputs[out_idx].GetTensorData<uint8_t>();
      const uint8_t* actual = qnn_outputs[out_idx].GetTensorData<uint8_t>();
      for (size_t i = 0; i < element_count; ++i) {
        const int diff = std::abs(static_cast<int>(expected[i]) - static_cast<int>(actual[i]));
        EXPECT_LE(diff, max_abs_diff) << "Output element " << i << " differs by " << diff
                                      << " (cpu_ref=" << static_cast<int>(expected[i])
                                      << ", qnn=" << static_cast<int>(actual[i]) << ")";
      }
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
      const int8_t* expected = cpu_outputs[out_idx].GetTensorData<int8_t>();
      const int8_t* actual = qnn_outputs[out_idx].GetTensorData<int8_t>();
      for (size_t i = 0; i < element_count; ++i) {
        const int diff = std::abs(static_cast<int>(expected[i]) - static_cast<int>(actual[i]));
        EXPECT_LE(diff, max_abs_diff) << "Output element " << i << " differs by " << diff
                                      << " (cpu_ref=" << static_cast<int>(expected[i])
                                      << ", qnn=" << static_cast<int>(actual[i]) << ")";
      }
    } else {
      FAIL() << "RunAndVerifyLayerNormOutput: unexpected output element type " << elem_type;
    }
  }
}

}  // namespace

// Unsigned X (UFIXED_POINT_8) + signed scale (SFIXED_POINT_8): the exact combination the QNN HTP
// LayerNorm validator rejects. DQLayerNormFusion must resign the scale to UFIXED_POINT_8 so the
// node stays on HTP. Bias is a matched (non-resigned) 8-bit pass-through -- this test is about
// the scale-resign path only.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_UnsignedX_SignedScale) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_UnsignedX_SignedScale";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Prove DQLayerNormFusion actually fired (not the default op-builder, which would leave the
  // scale as SFIXED_POINT_8): scale must be converted to UFIXED_POINT_8 with offset = 0 - 128 = -128.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Reverse direction: signed X (SFIXED_POINT_8) + unsigned scale (UFIXED_POINT_8). Same mismatch,
// opposite sign; the fusion must resign the scale to SFIXED_POINT_8. Bias is a matched 8-bit
// pass-through.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_SignedX_UnsignedScale) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_SignedX_UnsignedScale";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/true, /*scale_signed=*/false, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Prove the fusion fired: scale must be converted to SFIXED_POINT_8 with offset = -128 - (-128) = 0.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
}

// X and scale already share the same sign (both unsigned): the fusion must not fire (no mismatch
// to fix), and the default op-builder path already handles this combination directly. Bias is a
// matched 8-bit pass-through. Verifies that matched scale/bias doesn't trigger the fusion.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_Skip_AlreadyMatchingSign) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_Skip_AlreadyMatchingSign";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/false, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Prove no conversion happened: scale keeps its original UFIXED_POINT_8 / zero-point-128 encoding
  // (QNN offset = -128), i.e. no "_resigned" tensor was substituted in.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Unsigned X + matched unsigned scale + mismatched signed bias: scale doesn't need resign, but
// bias does. The fusion must activate and resign only the bias, leaving the matched scale untouched.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_BiasOnly_UnsignedX_MismatchedSignedBias) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_BiasOnly_UnsignedX_MismatchedSignedBias";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/false, /*scale_per_channel=*/false,
                                        BiasKind::kMismatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Scale was already matched -- must stay untouched (original UFIXED_POINT_8, offset -128).
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
  // Bias was the mismatched operand -- must be converted to UFIXED_POINT_8, offset = 0 - 128 = -128.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Signed X + matched signed scale + mismatched unsigned bias: symmetric to the above,
// verifying the reverse direction.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_BiasOnly_SignedX_MismatchedUnsignedBias) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_BiasOnly_SignedX_MismatchedUnsignedBias";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/true, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMismatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Scale was already matched -- must stay untouched (original SFIXED_POINT_8, offset 0).
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
  // Bias was the mismatched operand -- must be converted to SFIXED_POINT_8, offset = -128 - (-128) = 0.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
}

// Mismatched sign but per-channel (not per-tensor) scale quantization: the fusion cannot resign a
// per-channel scale offline via a single zero-point shift, so it rejects. This test isolates that
// condition by starting from a configuration that would work if scale were per-tensor (unsigned X +
// signed scale + matched int32 bias), then changing only the scale to per-channel. The fallback to
// CPU EP verifies the rejection behavior.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_Skip_PerChannelScale) {
  ProviderOptions opts = GetProviderOptions();

  // Start from matched bias (int32) so the only rejection reason is per-channel scale.
  RunQnnModelTest(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/true,
                                        BiasKind::kInt32),
      opts, 17,
      EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-2f)});
}

// Unsigned X + mismatched signed scale + mismatched signed bias: resigning both scale and bias to
// UFIXED_POINT_8 lands on UFIXED_POINT_8/UFIXED_POINT_8/UFIXED_POINT_8, a QNN-supported INT8
// config. Exercises the bias-resign branch in CreateOrValidateOnQnn (the scale-only tests above
// never touch it, since their bias is a matched 8-bit pass-through via BiasKind::kMatched8Bit).
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_UnsignedX_MismatchedBias) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_UnsignedX_MismatchedBias";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMismatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Both scale and bias were mismatched -- both must land on UFIXED_POINT_8.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Signed X + mismatched unsigned scale + mismatched unsigned bias: resigning both lands on
// SFIXED_POINT_8/SFIXED_POINT_8/SFIXED_POINT_8. Real HTP hardware accepts and correctly computes
// this combination (verified: no output mismatch), so the fusion firing here is correct.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_SignedX_MismatchedBias) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_SignedX_MismatchedBias";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/true, /*scale_signed=*/false, /*scale_per_channel=*/false,
                                        BiasKind::kMismatched8Bit),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  // Both scale and bias were mismatched -- both must land on SFIXED_POINT_8.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
}

// Boundary coverage for the exact +/-128 zero-point shift: forces the first/last channel's gamma
// to quantize to the raw-byte extremes (q=-128/0 and q=127/255 -- see BuildDQLayerNormSignFixupTestCase's
// `boundary_gamma`), so a wrong shift direction or an off-by-one at the saturation edge would
// surface as an output mismatch instead of being masked by the other tests' narrow mid-range values.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_Boundary_UnsignedX_SignedScale) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_Boundary_UnsignedX_SignedScale";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit, /*boundary_gamma=*/true),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
  // Bias is matched (unsigned) -- must stay untouched, not accidentally resigned a second time.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Reverse direction of the boundary test above: signed X + unsigned scale, same gamma extremes.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_Boundary_SignedX_UnsignedScale) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_Boundary_SignedX_UnsignedScale";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/true, /*scale_signed=*/false, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit, /*boundary_gamma=*/true),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
  // Bias is matched (signed) -- must stay untouched.
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_SFIXED_POINT_8,
                          std::make_pair(0.01f, 0));
}

// Unsigned X + signed scale mismatch with no bias: the fusion handles scale resignation
// correctly even when bias is absent. Tests the kNone bias path.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_UnsignedX_SignedScale_NoBias) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_UnsignedX_SignedScale_NoBias";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kNone),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Non-default zero points on both scale and bias: exercises FlipFixedPoint8Sign's offset
// arithmetic away from the common zero_point=0/128 case that every other test above uses.
// ONNX zero_point=5 for the signed scale -> QNN offset=-5 -> after the +128 shift (signed to
// unsigned), resigned offset = -5 - 128 = -133. ONNX zero_point=7 for the (mismatched, signed)
// bias -> QNN offset=-7 -> resigned offset = -7 - 128 = -135.
// (zero_point=5/7, not something larger like 10, to keep gamma's raw q in [80,120] plus the zero
// point within int8 range -- a bigger zero point here would silently overflow the *test's own*
// int8 initializer data, not anything under test.)
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_NonDefaultZeroPoints) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_NonDefaultZeroPoints";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMismatched8Bit, /*boundary_gamma=*/false,
                                        /*boundary_beta=*/false, /*scale_zero_point=*/5,
                                        /*bias_zero_point=*/7),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -133));
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -135));
}

// Bias boundary coverage: forces the bias's first/last channel to the raw-byte extremes (mirrors
// the scale Boundary_* tests above) while the bias itself is the mismatched (resigned) operand --
// the earlier boundary tests only ever resign scale, with bias as an untouched pass-through.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_Boundary_BiasOnly) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_Boundary_BiasOnly";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/false, /*scale_per_channel=*/false,
                                        BiasKind::kMismatched8Bit, /*boundary_gamma=*/false,
                                        /*boundary_beta=*/true),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/2, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Scale/bias at rank 3 ({1, 1, C}), broadcastable but matching X's rank -- as opposed to every
// other test above, which uses rank 1 ({C}). Exercises the HasNonOneDimBeforeLastAxis-passing
// shape path that the review flagged as untested.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_BroadcastRank3ScaleBias) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_BroadcastRank3ScaleBias";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit, /*boundary_gamma=*/false,
                                        /*boundary_beta=*/false, /*scale_zero_point=*/std::nullopt,
                                        /*bias_zero_point=*/std::nullopt, /*axis=*/-1,
                                        /*broadcast_scale_bias=*/true),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Explicit non-negative axis (rank 3, axis=2 == the last axis, same as the implicit axis=-1 used
// by every other test above) -- proves the axis-normalization logic in TryFusion handles a
// positive axis value, not just the default negative one.
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_ExplicitPositiveAxis) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_ExplicitPositiveAxis";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunAndVerifyLayerNormOutput(
      BuildDQLayerNormSignFixupTestCase(/*x_signed=*/false, /*scale_signed=*/true, /*scale_per_channel=*/false,
                                        BiasKind::kMatched8Bit, /*boundary_gamma=*/false,
                                        /*boundary_beta=*/false, /*scale_zero_point=*/std::nullopt,
                                        /*bias_zero_point=*/std::nullopt, /*axis=*/2),
      opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 1);
  AssertOpInputInQnnGraph(json_dir, "LayerNorm", /*input_index=*/1, QNN_DATATYPE_UFIXED_POINT_8,
                          std::make_pair(0.01f, -128));
}

// Two separate QDQ LayerNorm subgraphs (independent X/output tensors) share the SAME original
// scale initializer, both needing the same unsigned-X/signed-scale resign. Verifies the fusion
// derives a fresh, independently-named resigned tensor per consumer rather than mutating the
// shared initializer bytes in place (which would corrupt whichever consumer runs/reads second).
TEST_F(QnnHTPBackendTests, DQLayerNormFusion_SharedScaleInitializer) {
  const std::filesystem::path json_dir = "DQLayerNormFusion_SharedScaleInitializer";
  std::filesystem::remove_all(json_dir);
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  auto build_test_case = [](ModelTestBuilder& builder) {
    constexpr int64_t N = 1;
    constexpr int64_t S = 8;
    constexpr int64_t C = 16;
    constexpr float kXScale = 0.02f;
    constexpr float kScaleScale = 0.01f;

    // One shared signed-int8 scale initializer, consumed by two independent DQ nodes below.
    std::vector<int8_t> scale_q_values(static_cast<size_t>(C));
    for (int64_t i = 0; i < C; ++i) {
      const float gamma = 0.8f + 0.4f * (static_cast<float>(i) / static_cast<float>(C - 1));
      scale_q_values[static_cast<size_t>(i)] = static_cast<int8_t>(std::lround(gamma / kScaleScale));
    }
    builder.MakeInitializer<int8_t>("shared_scale_q", {C}, scale_q_values);
    builder.AddDequantizeLinearNode<int8_t>("dq_scale_a", "shared_scale_q", kScaleScale,
                                            static_cast<int8_t>(0), "scale_f32_a");
    builder.AddDequantizeLinearNode<int8_t>("dq_scale_b", "shared_scale_q", kScaleScale,
                                            static_cast<int8_t>(0), "scale_f32_b");

    for (const std::string& suffix : {std::string("a"), std::string("b")}) {
      auto input_def = TestInputDef<uint8_t>({N, S, C}, /*is_initializer=*/false,
                                             static_cast<uint8_t>(0), static_cast<uint8_t>(255));
      MakeTestInput<uint8_t>(builder, "input_q_" + suffix, input_def);
      builder.AddDequantizeLinearNode<uint8_t>("dq_x_" + suffix, "input_q_" + suffix, kXScale,
                                               static_cast<uint8_t>(128), "x_f32_" + suffix);
      builder.AddNode("ln_" + suffix, "LayerNormalization",
                      {"x_f32_" + suffix, "scale_f32_" + suffix}, {"y_f32_" + suffix}, kOnnxDomain,
                      {builder.MakeScalarAttribute("axis", static_cast<int64_t>(-1)),
                       builder.MakeScalarAttribute("epsilon", 1e-5f)});
      builder.AddQuantizeLinearNode<uint8_t>("q_y_" + suffix, "y_f32_" + suffix, 0.05f,
                                             static_cast<uint8_t>(128), "output_" + suffix);
      builder.MakeOutput("output_" + suffix);
    }
  };

  // RunAndVerifyLayerNormOutput compares each output against a CPU-EP reference: if resigning
  // the shared initializer for one consumer corrupted the bytes the other consumer reads, that
  // consumer's QNN output would diverge from its CPU reference here.
  RunAndVerifyLayerNormOutput(build_test_case, opts, 17, ExpectedEPNodeAssignment::All);

  AssertOpInQnnGraph(json_dir, "LayerNorm", 2);
  // AssertOpInputInQnnGraph only supports a single node of a given type (see its ASSERT_EQ on
  // matched_node), so with two LayerNorm nodes here we can't use it to inspect either one's
  // scale tensor directly; the output-correctness check above is the applicable proof instead.
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
