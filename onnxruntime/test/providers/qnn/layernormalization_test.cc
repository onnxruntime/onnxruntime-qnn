// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <optional>
#include <string>

#include <gsl/util>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

constexpr float kLayerNormBiasAbsMax = 0.11f;

// Runs an LayerNorm model on the QNN CPU backend. Checks the graph node assignment and that inference
// outputs for QNN and CPU match.
static void RunLayerNormCpuTest(const TestInputDef<float>& input_def,
                                const TestInputDef<float>& scale_def,
                                const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                ExpectedEPNodeAssignment expected_ep_assignment) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "cpu";
  provider_options["offload_graph_io_quantization"] = "0";

  RunQnnModelTest(BuildOpTestCase<float>("layer_norm_node", "LayerNormalization", {input_def, scale_def}, {}, attrs),
                  provider_options,
                  17,
                  EPVerificationParams{expected_ep_assignment});
}

// Disabled all QNN CPU LayerNorm tests due to bug in 2.42 SDK

TEST_F(QnnCPUBackendTests, DISABLED_LayerNorm) {
  RunLayerNormCpuTest(TestInputDef<float>({2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                      TestInputDef<float>({2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                      {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, DISABLED_LayerNorm1D_Axis0) {
  RunLayerNormCpuTest(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                      {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, DISABLED_LayerNorm1D_AxisLast) {
  RunLayerNormCpuTest(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                      TestInputDef<float>({3}, false, GetFloatDataInRange(0.0f, 10.0f, 3)),
                      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
                      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, DISABLED_LayerNorm2D) {
  RunLayerNormCpuTest(TestInputDef<float>({1, 2, 3, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 18)),
                      TestInputDef<float>({1, 2, 3, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 18)),
                      {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, DISABLED_LayerNorm3D) {
  RunLayerNormCpuTest(TestInputDef<float>({1, 2, 3, 3, 4}, false, GetFloatDataInRange(0.0f, 10.0f, 72)),
                      TestInputDef<float>({1, 2, 3, 3, 4}, false, GetFloatDataInRange(0.0f, 10.0f, 72)),
                      {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                      ExpectedEPNodeAssignment::All);
}

template <typename InputQType, typename ScaleQType, typename OutputQType = InputQType>
GetTestQDQModelFn<OutputQType> BuildQDQLayerNormTestCase(const TestInputDef<float>& input_def,
                                                         const TestInputDef<float>& scale_def,
                                                         const TestInputDef<float>& bias_def,
                                                         const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                         bool use_contrib_qdq_ops,
                                                         std::optional<float> bias_scale = std::nullopt,
                                                         bool float_bias = false) {
  return [input_def, scale_def, bias_def, attrs, use_contrib_qdq_ops,
          bias_scale, float_bias](ModelTestBuilder& builder,
                                  std::vector<QuantParams<OutputQType>>& output_qparams) {
    std::vector<std::string> layer_norm_inputs;

    // X -> Q -> DQ ->
    MakeTestInput(builder, "X", input_def);
    QuantParams<InputQType> input_qparams = GetTestInputQuantParams<InputQType>(input_def);
    std::string x_qdq_name = AddQDQNodePair<InputQType>(builder, "qdq0", "X", input_qparams.scale, input_qparams.zero_point,
                                                        use_contrib_qdq_ops);
    layer_norm_inputs.push_back(x_qdq_name);

    QuantParams<ScaleQType> scale_qparams = GetTestInputQuantParams<ScaleQType>(scale_def);

    if (scale_def.IsInitializer() && scale_def.IsRawData()) {
      // Quantized(scale weights) -> DQ ->
      std::vector<float> scale_scales = {scale_qparams.scale};
      std::vector<ScaleQType> scale_zps = {scale_qparams.zero_point};
      std::vector<int64_t> scale_shape = scale_def.GetShape();
      std::vector<ScaleQType> quantized_scales(SizeOfShape(scale_shape));
      QuantizeValues<float, ScaleQType>(scale_def.GetRawData(), quantized_scales, scale_shape,
                                        scale_scales, scale_zps, std::nullopt);

      builder.MakeInitializer<ScaleQType>("scale", scale_shape, quantized_scales);
      const std::string scale_qdq = "scale_dq_out";
      builder.AddDequantizeLinearNode<ScaleQType>("scale_dq", "scale", scale_qparams.scale, scale_qparams.zero_point,
                                                  scale_qdq, use_contrib_qdq_ops);
      layer_norm_inputs.push_back(scale_qdq);
    } else {
      // scale input -> Q -> DQ ->
      MakeTestInput(builder, "scale", scale_def);
      auto scale_qdq = AddQDQNodePair<ScaleQType>(builder, "scale_qdq", "scale", scale_qparams.scale, scale_qparams.zero_point,
                                                  use_contrib_qdq_ops);
      layer_norm_inputs.push_back(scale_qdq);
    }

    if (!bias_def.GetShape().empty() && float_bias) {
      // Float initializer bias with no DQ, as emitted by exporters that leave norm biases unquantized.
      builder.MakeInitializer<float>("bias", bias_def.GetShape(), bias_def.GetRawData());
      layer_norm_inputs.push_back("bias");
    } else if (!bias_def.GetShape().empty()) {
      const float bias_scale_value =
          bias_scale.value_or(input_qparams.scale * scale_qparams.scale);
      layer_norm_inputs.push_back(
          MakeTestQDQBiasInput(builder, "bias", bias_def, bias_scale_value, use_contrib_qdq_ops));
    }

    // LayerNormalization
    builder.AddNode(
        "ln_node",
        "LayerNormalization",
        layer_norm_inputs,
        {"Y"},
        "",
        attrs);

    // layer_norm_output -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "final_qdq", "Y", output_qparams[0].scale,
                                                       output_qparams[0].zero_point, use_contrib_qdq_ops);
  };
}

// Runs a QDQ LayerNorm model on the QNN HTP backend. Checks the graph node assignment and that inference
// outputs for QNN are as accurate as CPU EP (compares against f32 model and QDQ model).
template <typename InputQType, typename ScaleQType>
static void RunLayerNormQDQTest(const TestInputDef<float>& input_def,
                                const TestInputDef<float>& scale_def,
                                const TestInputDef<float>& bias_def,
                                const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                ExpectedEPNodeAssignment expected_ep_assignment,
                                bool use_contrib_qdq_ops = false,
                                QDQTolerance tolerance = QDQTolerance()) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestQDQModelAccuracy(BuildOpTestCase<float>("layer_norm_node", "LayerNormalization", {input_def, scale_def}, {}, attrs),
                       BuildQDQLayerNormTestCase<InputQType, ScaleQType>(input_def, scale_def, bias_def, attrs,
                                                                         use_contrib_qdq_ops),
                       provider_options,
                       17,  // opset
                       expected_ep_assignment,
                       tolerance);
}

template <typename ActivationQType, typename ScaleQType, typename OutputQType>
static void RunLayerNormMixedPrecisionTest(const char* test_name,
                                           const TestInputDef<float>& input_def,
                                           const TestInputDef<float>& scale_def,
                                           const TestInputDef<float>& bias_def,
                                           Qnn_DataType_t expected_convert_type) {
  namespace fs = std::filesystem;
  const fs::path graph_dir = fs::temp_directory_path() /
                             (std::string("LayerNormMixedPrecision_") + test_name);
  fs::remove_all(graph_dir);
  ASSERT_TRUE(fs::create_directories(graph_dir));
  auto cleanup = gsl::finally([&graph_dir]() { fs::remove_all(graph_dir); });

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = graph_dir.string();
#ifdef __linux__
  provider_options["htp_arch"] = "73";
#endif

  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      test::MakeAttribute("axis", static_cast<int64_t>(-1))};

  std::vector<TestInputDef<float>> f32_inputs{input_def, scale_def};
  if (!bias_def.GetShape().empty()) {
    f32_inputs.push_back(bias_def);
  }

  // Match AIMET's independent int32 bias encoding over its real-value range.
  const float bias_scale = kLayerNormBiasAbsMax / 2147483647.0f;

  TestQDQModelAccuracy(BuildOpTestCase<float>("layer_norm_node", "LayerNormalization", f32_inputs, {}, attrs),
                       BuildQDQLayerNormTestCase<ActivationQType, ScaleQType, OutputQType>(
                           input_def, scale_def, bias_def, attrs, /*use_contrib_qdq_ops=*/false,
                           bias_scale),
                       provider_options,
                       /*opset=*/21,
                       ExpectedEPNodeAssignment::All,
                       QDQTolerance());

  if (::testing::Test::IsSkipped()) {
    return;
  }
  AssertOpInQnnGraph(graph_dir, "LayerNorm", 1);
  AssertOpInQnnGraph(graph_dir, "Convert", 1);
  AssertConvertOutputDataType(graph_dir, expected_convert_type);
  AssertQnnGraphInputCount(graph_dir, 1);
}

TEST_F(QnnHTPBackendTests, LayerNormMixedPrecisionU16ActivationU8Output) {
  RunLayerNormMixedPrecisionTest<uint16_t, uint8_t, uint8_t>(
      "u16ActivationU8Output",
      TestInputDef<float>({1, 4, 8}, false, GetFloatDataInRange(0.0f, 10.0f, 32)),
      TestInputDef<float>({8}, true, GetFloatDataInRange(-1.0f, 1.0f, 8)),
      TestInputDef<float>({8}, true, GetFloatDataInRange(-kLayerNormBiasAbsMax, kLayerNormBiasAbsMax, 8)),
      QNN_DATATYPE_UFIXED_POINT_8);
}

TEST_F(QnnHTPBackendTests, LayerNormMixedPrecisionU8ActivationU16Output) {
  RunLayerNormMixedPrecisionTest<uint8_t, uint8_t, uint16_t>(
      "u8ActivationU16Output",
      TestInputDef<float>({1, 4, 8}, false, GetFloatDataInRange(0.0f, 10.0f, 32)),
      TestInputDef<float>({8}, true, GetFloatDataInRange(-1.0f, 1.0f, 8)),
      TestInputDef<float>({8}, true, GetFloatDataInRange(-kLayerNormBiasAbsMax, kLayerNormBiasAbsMax, 8)),
      QNN_DATATYPE_UFIXED_POINT_16);
}

// axis=0 on rank-3 flattens exactly ([1,2,3] -> [6]), so the builder lowers it to a
// single last-axis LayerNorm instead of falling back.
TEST_F(QnnHTPBackendTests, LayerNorm1DAxis0Flattened) {
  RunLayerNormQDQTest<uint8_t, uint8_t>(TestInputDef<float>({1, 2, 3}, false, 0.0f, 10.0f),
                                        TestInputDef<float>({1, 2, 3}, true, 0.0f, 10.0f),
                                        TestInputDef<float>(),
                                        {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of 8-bit QDQ LayerNorm with a static scale input.
TEST_F(QnnHTPBackendTests, LayerNorm1D_LastAxis_StaticScale_AU8_WU8) {
  RunLayerNormQDQTest<uint8_t, uint8_t>(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                                        TestInputDef<float>({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3)),
                                        TestInputDef<float>(),  // Implicit bias input
                                        {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
                                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of 8-bit QDQ LayerNorm with a static scale input and an explicit bias input (static).
TEST_F(QnnHTPBackendTests, LayerNorm1D_LastAxis_StaticScale_StaticBias_AU8_WU8_BU8) {
  RunLayerNormQDQTest<uint8_t, uint8_t>(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                                        TestInputDef<float>({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3)),
                                        TestInputDef<float>({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3)),
                                        {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
                                        ExpectedEPNodeAssignment::All);
}

// A float initializer bias (no DQ) must not break the QDQ group: LayerNorm stays one quantized op.
TEST_F(QnnHTPBackendTests, LayerNormFloatBiasKeepsQdqGroup) {
  namespace fs = std::filesystem;
  const fs::path graph_dir = "LayerNormFloatBias";
  fs::remove_all(graph_dir);
  ASSERT_TRUE(fs::create_directories(graph_dir));
  auto cleanup = gsl::finally([&graph_dir]() { fs::remove_all(graph_dir); });

  const TestInputDef<float> input_def({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6));
  const TestInputDef<float> scale_def({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3));
  const TestInputDef<float> bias_def({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3));
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{test::MakeAttribute("axis", static_cast<int64_t>(-1))};

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = graph_dir.string();

  // The f32 reference includes the bias so the output quantization range covers it; without
  // the bias the QDQ output clips and the accuracy comparison cannot see the bias encoding.
  TestQDQModelAccuracy(BuildOpTestCase<float>("layer_norm_node", "LayerNormalization", {input_def, scale_def, bias_def}, {}, attrs),
                       BuildQDQLayerNormTestCase<uint8_t, uint8_t>(input_def, scale_def, bias_def, attrs,
                                                                   /*use_contrib_qdq_ops=*/false, std::nullopt,
                                                                   /*float_bias=*/true),
                       provider_options,
                       17,  // opset
                       ExpectedEPNodeAssignment::All);

  if (::testing::Test::IsSkipped()) {
    return;
  }
  AssertOpInQnnGraph(graph_dir, "LayerNorm", 1);
  // Only the graph I/O contributes a Q and a DQ; a LayerNorm left in float would add one of each.
  AssertOpInQnnGraph(graph_dir, "Dequantize", 1);
  AssertOpInQnnGraph(graph_dir, "Quantize", 1);
}

// The float bias is encoded from the bias's own range (absmax / INT32_MAX), not from
// x_scale * gamma_scale, so a wide activation range must not leak into the bias precision.
TEST_F(QnnHTPBackendTests, LayerNormFloatBiasWideActivationRange) {
  const TestInputDef<float> input_def({1, 4, 8}, false, GetFloatDataInRange(0.0f, 1.0e6f, 32));
  const TestInputDef<float> scale_def({8}, true, GetFloatDataInRange(0.001f, 0.01f, 8));
  const TestInputDef<float> bias_def({8}, true, GetFloatDataInRange(0.0f, 1.0f, 8));
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{test::MakeAttribute("axis", static_cast<int64_t>(-1))};

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestQDQModelAccuracy(
      BuildOpTestCase<float>("layer_norm_node", "LayerNormalization", {input_def, scale_def, bias_def}, {}, attrs),
      BuildQDQLayerNormTestCase<uint8_t, uint8_t>(input_def, scale_def, bias_def, attrs,
                                                  /*use_contrib_qdq_ops=*/false, std::nullopt,
                                                  /*float_bias=*/true),
      provider_options, 17, ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, LayerNorm1D_QNN2_24_ImplicitBias_ValidationBug) {
  // QNN 2.24 to 2.27: LayerNorm fails validation (intermittent) if the bias input is not provided. QNN EP will provide
  // an explicit bias of all zeros to get around this bug.
  // QNN 2.28.0: Validation bug is fixed, but get accuracy errors.
  // QNN 2.28.2: All fixed.
  for (size_t i = 0; i < 15; i++) {  // Run it multiple times since this is an intermittent bug.
    RunLayerNormQDQTest<uint16_t, uint8_t>(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 1.0f, 6)),
                                           TestInputDef<float>({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3)),
                                           TestInputDef<float>(),  // Implicit bias input
                                           {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
                                           ExpectedEPNodeAssignment::All,
                                           true);
  }
}

TEST_F(QnnHTPBackendTests, LayerNorm1D_LastAxis_StaticScale_AU16_WU8) {
  // QNN 2.28.0: Get accuracy errors.
  // QNN 2.28.2: All fixed.
  RunLayerNormQDQTest<uint16_t, uint8_t>(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                                         TestInputDef<float>({3}, true, GetFloatDataInRange(0.0f, 1.0f, 3)),  // Static
                                         TestInputDef<float>(),
                                         {test::MakeAttribute("axis", static_cast<int64_t>(-1))},  // Last axis
                                         ExpectedEPNodeAssignment::All,
                                         true);  // Use 'com.microsoft' Q/DQ ops
}

// Test accuracy of 8-bit QDQ LayerNorm with a dynamic scale input.
//
// TODO(adrianlizarraga): Fails to finalize with QNN SDK 2.22. Still fails on QNN SDK 2.36.1.
// Verbose logs:
// Starting stage: Graph Transformations and Optimizations
// C:\...\QNN\HTP\HTP\src\hexagon\prepare\graph_prepare.cc:203:ERROR:could not create op: q::flat_to_vtcm
// C:\...\QNN\HTP\HTP\src\hexagon\prepare\graph_prepare.cc:1187:ERROR:Op 0x102800000013 preparation failed with err:-1
// Completed stage: Graph Transformations and Optimizations (6247 us)
// QnnDsp <E> "node_token_15" generated: could not create op
// QnnDsp <E> RouterWindows graph prepare failed 12
// QnnDsp <E> Failed to finalize graph (id: 1) with err 1002
// QnnDsp <V> Wake up free backend 1 thread(s)
// QnnDsp <I> QnnGraph_finalize done. status 0x3ea
// Failed to finalize QNN graph.
TEST_F(QnnHTPBackendTests, DISABLED_LayerNorm1D_LastAxis_DynamicScale) {
  RunLayerNormQDQTest<uint8_t, uint8_t>(TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
                                        TestInputDef<float>({3}, false, GetFloatDataInRange(0.0f, 1.0f, 3)),  // Dynamic
                                        TestInputDef<float>(),
                                        {test::MakeAttribute("axis", static_cast<int64_t>(-1))},  // Last axis
                                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, LayerNorm_Decomposed_ScaleAndBiasMisaligned) {
  // scale + bias both misaligned -> LN, Mul (intermediate), Add (final)
  RunLayerNormQDQTest<uint8_t, uint8_t>(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
      // Full-rank scale with non-1 dim before the normalized axis -> externalize_scale.
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.1f, 1.0f, 6)),
      // Full-rank bias with non-1 dim before the normalized axis -> externalize_bias.
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.0f, 1.0f, 6)),
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, LayerNorm_Decomposed_ScaleMisaligned_NoBias) {
  // scale misaligned, no bias -> LN, Mul (final)
  RunLayerNormQDQTest<uint8_t, uint8_t>(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.1f, 1.0f, 6)),
      TestInputDef<float>(),  // No bias.
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, LayerNorm_Decomposed_BiasMisaligned_ScaleAligned) {
  // scale aligned, bias misaligned -> LN(scale), Add (final)
  RunLayerNormQDQTest<uint8_t, uint8_t>(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
      // 1D scale aligned with X.shape[axis:]=[3], does not need externalization.
      TestInputDef<float>({3}, true, GetFloatDataInRange(0.1f, 1.0f, 3)),
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.0f, 1.0f, 6)),
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All);
}

// 16-bit activations + 8-bit weights through the decomposition path. Exercises the 16-bit
// const_buf dispatch in the synthesized identity scale and the 16-bit branches of bias
// requantization (which the 8/8 decomposition tests above don't cover).
TEST_F(QnnHTPBackendTests, LayerNorm_Decomposed_ScaleAndBiasMisaligned_A16W8) {
  RunLayerNormQDQTest<uint16_t, uint8_t>(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.1f, 1.0f, 6)),
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.0f, 1.0f, 6)),
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All,
      true);  // Use 'com.microsoft' Q/DQ ops (uint16).
}

// Small-amplitude scale forces the synthesized "ones" tensor to saturate when quantized
// in the user's scheme: u8 over [0, 0.005] gives scale ≈ 1.96e-5, so round(1.0/scale) =
// 51000 saturates to 255 ≈ 0.005 — a 200× silent error in the identity scale. The op
// builder detects the saturation (deq != 1.0 within an LSB) and rejects the decomposition,
// so QNN reports the node as unsupported and the model falls back to CPU EP.
TEST_F(QnnHTPBackendTests, LayerNorm_Decomposed_SmallAmplitudeScale_FallsBack) {
  RunLayerNormQDQTest<uint8_t, uint8_t>(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(0.0f, 10.0f, 6)),
      // Tight scale range [0, 0.005] -> u8 quant scale ≈ 1.96e-5; quantizing 1.0 saturates.
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.0f, 0.005f, 6)),
      TestInputDef<float>(),
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::None);
}

static void RunLayerNormTest(const TestInputDef<float>& input_def,
                             const TestInputDef<float>& scale_def,
                             const TestInputDef<float>& bias_def,
                             const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                             ExpectedEPNodeAssignment expected_ep_assignment,
                             float fp32_abs_err = 0.01f) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif

  GetTestModelFn model_fn =
      bias_def.GetShape().empty()
          ? BuildOpTestCase<float>("layer_norm_node", "LayerNormalization",
                                   {input_def, scale_def}, {}, attrs)
          : BuildOpTestCase<float, int64_t>("layer_norm_node", "LayerNormalization",
                                            {input_def, scale_def}, {}, {bias_def}, attrs);

  RunQnnModelTest(model_fn,
                  provider_options,
                  17,  // opset
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err)});
}

TEST_F(QnnHTPBackendTests, LayerNorm_fp_standard_test) {
  RunLayerNormTest(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6)),
      TestInputDef<float>({3}, true, GetFloatDataInRange(0.5f, 1.5f, 3)),
      TestInputDef<float>({3}, true, GetFloatDataInRange(-0.1f, 0.1f, 3)),
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All);
}

// Multi-axis trailing reduction (axis=1 on rank-4): flattened to a single last-axis
// LayerNorm instead of falling back to CPU.
TEST_F(QnnHTPBackendTests, LayerNormFpMultiAxisFlattened) {
  RunLayerNormTest(
      TestInputDef<float>({1, 2, 4, 1}, false, GetFloatDataInRange(-1.0f, 1.0f, 8)),
      TestInputDef<float>({2, 4, 1}, true, GetFloatDataInRange(0.5f, 1.5f, 8)),
      TestInputDef<float>(),  // No bias.
      {test::MakeAttribute("axis", static_cast<int64_t>(1))},
      ExpectedEPNodeAssignment::All);
}

// Multi-axis with bias: the bias flattens alongside scale.
TEST_F(QnnHTPBackendTests, LayerNormFpMultiAxisFlattenedWithBias) {
  RunLayerNormTest(
      TestInputDef<float>({1, 2, 4, 1}, false, GetFloatDataInRange(-1.0f, 1.0f, 8)),
      TestInputDef<float>({2, 4, 1}, true, GetFloatDataInRange(0.5f, 1.5f, 8)),
      TestInputDef<float>({2, 4, 1}, true, GetFloatDataInRange(-0.1f, 0.1f, 8)),
      {test::MakeAttribute("axis", static_cast<int64_t>(1))},
      ExpectedEPNodeAssignment::All);
}

// Already-flat rank-2 input: no reshape nodes needed, LN writes directly out.
TEST_F(QnnHTPBackendTests, LayerNormFpMultiAxisAlreadyFlat) {
  RunLayerNormTest(
      TestInputDef<float>({2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6)),
      TestInputDef<float>({3}, true, GetFloatDataInRange(0.5f, 1.5f, 3)),
      TestInputDef<float>(),  // No bias.
      {test::MakeAttribute("axis", static_cast<int64_t>(1))},
      ExpectedEPNodeAssignment::All);
}

// Standard LN with no bias.
TEST_F(QnnHTPBackendTests, LayerNorm_fp_no_bias) {
  RunLayerNormTest(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6)),
      TestInputDef<float>({3}, true, GetFloatDataInRange(0.5f, 1.5f, 3)),
      TestInputDef<float>(),  // No bias.
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All);
}

// FP decomposition: scale + bias both misaligned. Exercises the FP branch of the synthesized
// "ones" tensor (FLOAT_32 / FLOAT_16 dispatch) plus both Mul and Add lowerings in one shot.
// The other two FP misalignment shapes (scale-only, bias-only) hit the same FP synth-ones
// codepath and are already covered structurally by the QDQ Decomposed_* triplet.
TEST_F(QnnHTPBackendTests, LayerNorm_fp_decomposed) {
  RunLayerNormTest(
      TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6)),
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(0.5f, 1.5f, 6)),
      TestInputDef<float>({1, 2, 3}, true, GetFloatDataInRange(-0.1f, 0.1f, 6)),
      {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
      ExpectedEPNodeAssignment::All);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif
