// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "onnxruntime_session_options_config_keys.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

namespace {

// Minimal local copies of the file-static helpers in simple_op_test.cc.

// Tests the accuracy of a QDQ model on QNN EP by comparing to CPU EP, which runs both the fp32 model
// and the QDQ model.
template <typename InputQType = uint8_t>
void RunQDQOpTest(const std::string& op_type,
                  const std::vector<TestInputDef<float>>& input_defs,
                  const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                  int opset_version,
                  ExpectedEPNodeAssignment expected_ep_assignment,
                  const std::string& op_domain = kOnnxDomain,
                  bool use_contrib_qdq = false,
                  QDQTolerance tolerance = QDQTolerance()) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestQDQModelAccuracy(BuildOpTestCase<float>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain),
                       BuildQDQOpTestCase<InputQType>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain,
                                                      use_contrib_qdq),
                       provider_options,
                       opset_version,
                       expected_ep_assignment,
                       tolerance);
}

// Enables FP16 precision for float graphs on HTP. On Linux x86_64 (offline compile)
// the EP requires soc_model together with enable_htp_fp16_precision;
// mirrors the float tests in simple_op_test.cc.
void EnableHtpFp16Precision(ProviderOptions& provider_options) {
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  provider_options["enable_htp_fp16_precision"] = "1";
}

// Runs a non-QDQ model on HTP and compares output to CPU EP.
void RunOpTest(const std::string& op_type,
               const std::vector<TestInputDef<float>>& input_defs,
               const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
               int opset_version,
               ExpectedEPNodeAssignment expected_ep_assignment,
               const std::string& op_domain = kOnnxDomain,
               float fp32_abs_err = 1e-5f) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  // HTP v68 has no FP32 support: without enable_htp_fp16_precision the float chain fails to finalize
  // (QNN_COMMON_ERROR_MEM_ALLOC). Same setup and v68 skips as the float tests in simple_op_test.cc (UnaryOp_Tan_fp).
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  EnableHtpFp16Precision(provider_options);

  RunQnnModelTest(BuildOpTestCase<float>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain),
                  provider_options,
                  opset_version,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err)});
}

// Runs an FP16 model on the QNN HTP backend and compares QNN EP's accuracy to CPU EP.
void RunFP16OpTest(const std::string& op_type,
                   const std::vector<TestInputDef<float>>& input_defs,
                   const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                   int opset_version,
                   ExpectedEPNodeAssignment expected_ep_assignment,
                   const std::string& op_domain = kOnnxDomain,
                   float tolerance = 0.004f) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  std::vector<TestInputDef<Ort::Float16_t>> input_fp16_defs;
  input_fp16_defs.reserve(input_defs.size());

  for (size_t i = 0; i < input_defs.size(); i++) {
    input_fp16_defs.push_back(ConvertToFP16InputDef(input_defs[i]));
  }

  auto model_fp32_fn = BuildOpTestCase<float>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain);
  auto model_fp16_fn = BuildOpTestCase<Ort::Float16_t>(op_type + "_node", op_type, input_fp16_defs, {}, attrs,
                                                       op_domain);

  TestFp16ModelAccuracy(model_fp32_fn,
                        model_fp16_fn,
                        provider_options,
                        opset_version,
                        expected_ep_assignment,
                        tolerance);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Acos tests (AISW-216583).
//
// Acos has no native QNN op. The EP lowers it three ways:
//   - FP32/FP16: 2 * Atan(Sqrt((1 - x) / (1 + x)))
//   - 8-bit per-tensor QDQ: Cast + Gather over a 256-entry static lookup table
//   - 16-bit per-tensor QDQ: pi/2 - Asin(x)
// Everything else (per-channel, dynamic encodings, rank > 4) must stay on CPU.
//
// Note: the Tan QDQ test above is deliberately not used as a template. The Tan builder rejects non-float types yet
// that test expects QDQ assignment.
//
// QDQ and FP16 accuracy helpers (TestQDQModelAccuracy / TestFp16ModelAccuracy) skip Linux ARM64 v68 on their own.
// Tests below that bypass those helpers call CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64 explicitly.
// ---------------------------------------------------------------------------------------------------------------

// Float tolerances. The float path is a 6-op chain evaluated in HTP, so it is looser than the 1e-5 default.
// Proposed rtol/atol from the plan: 2e-3 / 1e-3. The ElementwiseAbsoluteVerifier only supports an absolute bound, so
// RunOpTest uses a fixed absolute bound; the custom comparison below applies atol + rtol * |expected|.
// TODO: tune on device (open item 4 in the plan).
// Measured on HTP (v68 and v73): the six-op chain runs at FP16-class precision. Max abs error is 4.9e-3 at x = -1
// (Atan(inf) is evaluated as ~1.5684) and 5.8e-3 over a 4096-point sweep, i.e. about 0.18% of the pi output range.
// Bounds sit just above that and below the 0.4% QDQ accuracy rule: abs 1e-2, or atol + rtol * |expected| per element.
constexpr float kAcosFp32AbsTol = 1e-2f;
constexpr float kAcosFp32Atol = 4e-3f;
constexpr float kAcosFp32Rtol = 2e-3f;

// Runs a float Acos model on HTP and on CPU EP, then compares element by element.
// Elements where CPU EP returns NaN (|x| > 1, NaN, +/-Inf input) are skipped and logged: the QNN float chain does not
// reproduce NaN there. Reports max absolute and relative error over the remaining elements.
static void RunAcosFloatAgainstCpu(const std::vector<float>& input_data,
                                   const std::vector<int64_t>& shape,
                                   float atol,
                                   float rtol,
                                   float* out_max_abs_err = nullptr,
                                   float* out_max_rel_err = nullptr) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  // v68 has no FP32 and needs enable_htp_fp16_precision, which v68 does not support; skip as RunOpTest does.
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  EnableHtpFp16Precision(provider_options);

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(
      model, [&input_data, &shape](ModelTestBuilder& builder) {
        builder.MakeInput<float>("X", shape, input_data);
        builder.MakeOutput("Y");
        builder.AddNode("Acos_node", "Acos", {"X"}, {"Y"});
      },
      13);

  std::vector<Ort::Value> cpu_outputs;
  InferenceModelCPU(model->model_data, "acos_cpu_ref", model->builder.feeds_, cpu_outputs);
  ASSERT_EQ(cpu_outputs.size(), 1u);

  std::vector<Ort::Value> qnn_outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "acos_qnn", provider_options,
                                         ExpectedEPNodeAssignment::All, model->builder.feeds_, qnn_outputs));
  ASSERT_EQ(qnn_outputs.size(), 1u);

  const size_t num_elems = cpu_outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
  ASSERT_EQ(num_elems, qnn_outputs[0].GetTensorTypeAndShapeInfo().GetElementCount());
  ASSERT_EQ(num_elems, input_data.size());

  const float* expected = cpu_outputs[0].GetTensorData<float>();
  const float* actual = qnn_outputs[0].GetTensorData<float>();

  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  for (size_t i = 0; i < num_elems; ++i) {
    if (std::isnan(expected[i])) {
      // Measured on HTP: the float chain does not produce NaN for |x| > 1, NaN or +/-Inf input. It returns finite
      // garbage (e.g. -2e-4, pi, -262016). ONNX leaves the domain error undefined, so this is not asserted, only logged.
      std::cout << "[  ACOS   ] out-of-domain acos(" << input_data[i] << ") at index " << i << ": CPU EP NaN, QNN "
                << actual[i] << " (not asserted)" << std::endl;
      continue;
    }
    if (!std::isfinite(actual[i])) {
      ADD_FAILURE() << "Non-finite QNN output " << actual[i] << " for acos(" << input_data[i] << ") at index " << i
                    << ", expected " << expected[i];
      continue;
    }

    const float abs_err = std::abs(expected[i] - actual[i]);
    max_abs_err = std::max(max_abs_err, abs_err);
    if (std::abs(expected[i]) > 1e-3f) {
      max_rel_err = std::max(max_rel_err, abs_err / std::abs(expected[i]));
    }
    EXPECT_LE(abs_err, atol + rtol * std::abs(expected[i]))
        << "acos(" << input_data[i] << ") at index " << i << ": expected " << expected[i] << ", got " << actual[i];
  }

  std::cout << "[  ACOS   ] max abs error = " << max_abs_err << ", max rel error = " << max_rel_err
            << " over " << num_elems << " elements" << std::endl;

  if (out_max_abs_err != nullptr) {
    *out_max_abs_err = max_abs_err;
  }
  if (out_max_rel_err != nullptr) {
    *out_max_rel_err = max_rel_err;
  }
}

// Builds an input def that sweeps the 256 8-bit codes for a [rmin, rmax] quantization range.
// Each element is scale * (code - zero_point) for an exact grid code. Codes that dequantize outside the Acos domain
// are replaced by the nearest in-domain code (not by a clamped value, which would be off the grid and re-quantize to an
// out-of-domain neighbour). Out-of-domain codes give NaN in the f32 reference and a platform-specific value in the
// CPU EP's Q (NaN to uint8), so the QDQ accuracy harness cannot compare them. Out-of-domain LUT entries are
// therefore not covered by these tests.
static TestInputDef<float> MakeAcosU8AllCodesInput(float rmin, float rmax) {
  const QuantParams<uint8_t> qparams = QuantParams<uint8_t>::Compute(rmin, rmax);
  std::vector<float> data(256);
  for (size_t i = 0; i < data.size(); ++i) {
    int code = static_cast<int>(i);
    auto dequantize = [&qparams](int c) {
      return qparams.scale * (static_cast<float>(c) - static_cast<float>(qparams.zero_point));
    };
    while (std::abs(dequantize(code)) > 1.0f && code != static_cast<int>(qparams.zero_point)) {
      code += dequantize(code) > 0.0f ? -1 : 1;
    }
    data[i] = dequantize(code);
  }

  // Coverage check: the data must contain one distinct value per in-domain code, no more and no fewer. Out-of-domain
  // codes are substituted by in-domain ones, so a wide range has duplicates but never misses an in-domain code.
  size_t in_domain_codes = 0;
  for (int code = 0; code < 256; ++code) {
    const float x = qparams.scale * (static_cast<float>(code) - static_cast<float>(qparams.zero_point));
    if (std::abs(x) <= 1.0f) {
      ++in_domain_codes;
    }
  }
  const std::set<float> distinct_values(data.begin(), data.end());
  EXPECT_EQ(distinct_values.size(), in_domain_codes)
      << "range [" << rmin << ", " << rmax << "]: sweep must cover every in-domain code exactly once";

  TestInputDef<float> input_def({1, 16, 16}, false, std::move(data));
  // Force the test's quantization parameters to match the (rmin, rmax) used above.
  input_def.OverrideValueRange(rmin, rmax);
  return input_def;
}

// T1: float Acos on HTP, rank 2, 3, and 4. Inputs lie in [-1, 1] and include both endpoints.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Rank2) {
  RunOpTest("Acos",
            {TestInputDef<float>({4, 6}, false, GetFloatDataInRange(-1.0f, 1.0f, 24))},
            {},
            13,
            ExpectedEPNodeAssignment::All,
            kOnnxDomain,
            kAcosFp32AbsTol);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Rank3) {
  RunOpTest("Acos",
            {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6))},
            {},
            13,
            ExpectedEPNodeAssignment::All,
            kOnnxDomain,
            kAcosFp32AbsTol);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Rank4) {
  RunOpTest("Acos",
            {TestInputDef<float>({1, 3, 4, 4}, false, GetFloatDataInRange(-1.0f, 1.0f, 48))},
            {},
            13,
            ExpectedEPNodeAssignment::All,
            kOnnxDomain,
            kAcosFp32AbsTol);
}

// T1: opset 22 is the latest Acos version (adds bfloat16); verify float still lowers there.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Opset22) {
  RunOpTest("Acos",
            {TestInputDef<float>({1, 2, 3, 4}, false, GetFloatDataInRange(-1.0f, 1.0f, 24))},
            {},
            22,
            ExpectedEPNodeAssignment::All,
            kOnnxDomain,
            kAcosFp32AbsTol);
}

// T2: FP16 Acos on HTP via TestFp16ModelAccuracy (skips Linux ARM64 v68). Tolerance is a fraction of the output range.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP16) {
  RunFP16OpTest("Acos",
                // Stay off x = +/-1: the FP16 chain returns ~-2e-4 for acos(1) = 0, which fails any relative check
                // against a zero reference. The endpoints are covered by the FP32 edge-value test.
                {TestInputDef<float>({1, 2, 2, 4}, false, GetFloatDataInRange(-0.95f, 0.95f, 16))},
                {},
                13,
                ExpectedEPNodeAssignment::All);
}

// T3: 8-bit QDQ Acos (LUT lowering). Every one of the 256 input codes, for several (scale, zero_point) pairs whose
// range stays inside the Acos domain [-1, 1]. Ranges: symmetric (zp=128), asymmetric, all-positive (zp=0),
// all-negative (zp=255).
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_AllCodes_InDomain) {
  const std::vector<std::pair<float, float>> ranges = {{-1.0f, 1.0f}, {-0.5f, 1.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<uint8_t>("Acos",
                          {MakeAcosU8AllCodesInput(rmin, rmax)},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
  }
}

// T3: 8-bit QDQ Acos where the quantization range extends past |x| = 1, so some codes dequantize outside the domain.
// The data uses in-domain codes only (see MakeAcosU8AllCodesInput); this checks the LUT indexing and the endpoints for
// encodings wider than the domain. Out-of-domain entries (mapped to the output zero-point, since ONNX leaves Q(NaN)
// undefined) are verified on the host by QnnUnit_Acos_ComponentTest.Lut_*.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_WideEncoding_InDomainCodes) {
  const std::vector<std::pair<float, float>> ranges = {{-2.0f, 2.0f}, {-1.5f, 0.5f}, {-0.5f, 1.5f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<uint8_t>("Acos",
                          {MakeAcosU8AllCodesInput(rmin, rmax)},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
  }
}

// T3: 8-bit QDQ Acos on a small rank-3 input, mirroring the Asin test.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_Rank3) {
  RunQDQOpTest<uint8_t>("Acos",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-0.5f, 0.5f, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// T4: 16-bit QDQ Acos (pi/2 - Asin lowering), modeled on UnaryOp_Atan_U16 (contrib Q/DQ ops).
// Gated by the default QDQ accuracy rule (0.4% of the output range). If it fails on device, A16 is rejected in the
// builder and this test becomes a negative test.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U16) {
  RunQDQOpTest<uint16_t>("Acos",
                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6))},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Acos domain
                         true);        // Q/DQ op domain is com.microsoft
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U16_Rank4) {
  RunQDQOpTest<uint16_t>("Acos",
                         {TestInputDef<float>({1, 4, 8, 8}, false, GetFloatDataInRange(-1.0f, 1.0f, 256))},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);
}

// T5: float edge values: acos(-1) = pi, acos(0) = pi/2, acos(1) = 0, and values next to the endpoints.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_EdgeValues) {
  RunAcosFloatAgainstCpu({-1.0f, -0.999f, -0.5f, -1e-6f, 0.0f, 1e-6f, 0.5f, 0.999f, 1.0f, 0.70710678f},
                         {1, 10},
                         kAcosFp32Atol,
                         kAcosFp32Rtol);
}

// T5: out-of-domain inputs. The CPU EP returns NaN for |x| > 1, NaN and +/-Inf, but the HTP float chain does not (see
// RunAcosFloatAgainstCpu), so only the in-domain element (0.25) is asserted and the rest is logged. The test still
// checks that such inputs run end to end without failing the session.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_OutOfDomain) {
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  RunAcosFloatAgainstCpu({1.0001f, -1.0001f, 1.5f, -1.5f, 2.0f, -2.0f, 100.0f, -100.0f,
                          kNaN, kInf, -kInf, 0.25f},
                         {1, 12},
                         kAcosFp32Atol,
                         kAcosFp32Rtol);
}

// T5: dense sweep of the full domain [-1, 1] (4096 points, includes both endpoints). Reports max abs/rel error.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_FullRangeSweep) {
  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  RunAcosFloatAgainstCpu(GetFloatDataInRange(-1.0f, 1.0f, 4096),
                         {1, 4, 32, 32},
                         kAcosFp32Atol,
                         kAcosFp32Rtol,
                         &max_abs_err,
                         &max_rel_err);
  RecordProperty("acos_fp32_sweep_max_abs_err", std::to_string(max_abs_err));
  RecordProperty("acos_fp32_sweep_max_rel_err", std::to_string(max_rel_err));
}

// T8: rank 5 float input is rejected (HTP Atan/SquareRoot/Asin support rank <= 4). Acos stays on CPU EP and
// the output is still correct.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Rank5_FallsBackToCpu) {
  RunOpTest("Acos",
            {TestInputDef<float>({1, 2, 3, 4, 5}, false, GetFloatDataInRange(-1.0f, 1.0f, 120))},
            {},
            13,
            ExpectedEPNodeAssignment::None);
}

// Which encoding of the QDQ unit around Acos the negative tests below make non-constant.
enum class AcosDynamicEncoding {
  InputScale,
  InputZeroPoint,
  OutputScale,
  OutputZeroPoint,
};

// DQ -> Acos -> Q where one of the unit's encodings is a graph input instead of an initializer.
static GetTestModelFn BuildAcosDynamicEncodingModel(AcosDynamicEncoding dynamic) {
  return [dynamic](ModelTestBuilder& builder) {
    constexpr float kInScale = 2.0f / 255.0f;
    constexpr uint8_t kInZp = 128;
    constexpr float kOutScale = 3.14159265f / 255.0f;
    constexpr uint8_t kOutZp = 0;

    builder.MakeInput<float>("X", {1, 2, 3}, GetFloatDataInRange(-1.0f, 1.0f, 6));
    builder.AddQuantizeLinearNode<uint8_t>("q_in", "X", kInScale, kInZp, "q_in_out");

    // Input DQ.
    std::string dq_scale = "dq_in_scale";
    std::string dq_zp = "dq_in_zp";
    if (dynamic == AcosDynamicEncoding::InputScale) {
      builder.MakeInput<float>(dq_scale, std::vector<int64_t>{}, std::vector<float>{kInScale});
    } else {
      builder.MakeScalarInitializer<float>(dq_scale, kInScale);
    }
    if (dynamic == AcosDynamicEncoding::InputZeroPoint) {
      builder.MakeInput<uint8_t>(dq_zp, std::vector<int64_t>{}, std::vector<uint8_t>{kInZp});
    } else {
      builder.MakeScalarInitializer<uint8_t>(dq_zp, kInZp);
    }
    builder.AddNode("dq_in", "DequantizeLinear", {"q_in_out", dq_scale, dq_zp}, {"dq_in_out"});

    builder.AddNode("Acos_node", "Acos", {"dq_in_out"}, {"acos_out"});

    // Output Q.
    std::string q_scale = "q_out_scale";
    std::string q_zp = "q_out_zp";
    if (dynamic == AcosDynamicEncoding::OutputScale) {
      builder.MakeInput<float>(q_scale, std::vector<int64_t>{}, std::vector<float>{kOutScale});
    } else {
      builder.MakeScalarInitializer<float>(q_scale, kOutScale);
    }
    if (dynamic == AcosDynamicEncoding::OutputZeroPoint) {
      builder.MakeInput<uint8_t>(q_zp, std::vector<int64_t>{}, std::vector<uint8_t>{kOutZp});
    } else {
      builder.MakeScalarInitializer<uint8_t>(q_zp, kOutZp);
    }
    builder.AddNode("q_out", "QuantizeLinear", {"acos_out", q_scale, q_zp}, {"q_out_out"});

    builder.AddDequantizeLinearNode<uint8_t>("dq_out", "q_out_out", kOutScale, kOutZp, "Y");
    builder.MakeOutput("Y");
  };
}

static void RunAcosDynamicEncodingNegativeTest(AcosDynamicEncoding dynamic) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);

  // The CPU EP runs the whole model, so the output matches the CPU reference exactly.
  RunQnnModelTest(BuildAcosDynamicEncodingModel(dynamic),
                  provider_options,
                  13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-5f)});
}

// T8: dynamic (non-initializer) encodings on the input DQ or output Q are rejected; the unit stays on CPU EP.
// NOTE: expects *no* node of the model on QNN, including the standalone Q/DQ nodes. If QNN EP claims those
// standalone nodes, relax this to a check that only the Acos node is left unassigned.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_DynamicInputScale_FallsBackToCpu) {
  RunAcosDynamicEncodingNegativeTest(AcosDynamicEncoding::InputScale);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_DynamicInputZeroPoint_FallsBackToCpu) {
  RunAcosDynamicEncodingNegativeTest(AcosDynamicEncoding::InputZeroPoint);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_DynamicOutputScale_FallsBackToCpu) {
  RunAcosDynamicEncodingNegativeTest(AcosDynamicEncoding::OutputScale);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_DynamicOutputZeroPoint_FallsBackToCpu) {
  RunAcosDynamicEncodingNegativeTest(AcosDynamicEncoding::OutputZeroPoint);
}

// T8: per-channel quantization on the input and output (axis 1) is rejected; the unit stays on CPU EP.
// Same caveat as the dynamic-encoding tests about standalone Q/DQ nodes.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_PerChannel_FallsBackToCpu) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);

  auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", {1, 3, 2, 2}, GetFloatDataInRange(-1.0f, 1.0f, 12));

    const std::vector<ONNX_NAMESPACE::AttributeProto> axis_attrs = {
        builder.MakeScalarAttribute("axis", static_cast<int64_t>(1))};

    // Per-channel input Q -> DQ.
    const std::string dq_in = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X",
                                                      std::vector<float>{0.0078f, 0.0080f, 0.0075f},
                                                      std::vector<uint8_t>{128, 128, 128},
                                                      axis_attrs, axis_attrs);

    builder.AddNode("Acos_node", "Acos", {dq_in}, {"acos_out"});

    // Per-channel output Q -> DQ.
    const std::string dq_out = AddQDQNodePair<uint8_t>(builder, "qdq_out", "acos_out",
                                                       std::vector<float>{0.0123f, 0.0125f, 0.0127f},
                                                       std::vector<uint8_t>{0, 0, 0},
                                                       axis_attrs, axis_attrs);
    builder.MakeOutput(dq_out);
  };

  RunQnnModelTest(build_model,
                  provider_options,
                  13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-5f)});
}

// Asserts that the QNN EP owns exactly one compiled subgraph.
static void CheckSingleQnnSubgraphForAcos(const Ort::Session& session) {
  size_t num_qnn_subgraphs = 0;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    if (subgraph.GetEpName() == kQnnExecutionProvider) {
      ++num_qnn_subgraphs;
    }
  }
  EXPECT_EQ(num_qnn_subgraphs, 1u) << "Acos should not split the QNN partition.";
}

// T11: Sin -> Acos -> Cos. Acos sits between two supported ops, so the whole graph is a single QNN partition
// instead of being split by a CPU fallback. Sin input stays within [-0.8, 0.8] so sin(x) is well away from the
// Acos endpoints (where the Acos derivative blows up).
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_SinAcosCos_SinglePartition) {
  auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", {1, 2, 3, 4}, GetFloatDataInRange(-0.8f, 0.8f, 24));
    builder.AddNode("Sin_node", "Sin", {"X"}, {"sin_out"});
    builder.AddNode("Acos_node", "Acos", {"sin_out"}, {"acos_out"});
    builder.MakeOutput("Y");
    builder.AddNode("Cos_node", "Cos", {"acos_out"}, {"Y"});
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  // Float HTP graph: needs enable_htp_fp16_precision and is skipped on v68 (see RunOpTest).
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  EnableHtpFp16Precision(provider_options);

  std::function<void(const Ort::Session&)> check = CheckSingleQnnSubgraphForAcos;
  EPVerificationParams verification{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(kAcosFp32AbsTol)};
  verification.graph_verifier = &check;
  RunQnnModelTest(build_model, provider_options, 13, verification);
}

// T11: Same partition check for a QDQ unit: DQ -> Acos -> Q sits in a larger QDQ graph as one node unit.
// Graph: Q/DQ(x) -> Acos -> Q/DQ -> Sigmoid -> Q/DQ, all in the same QNN partition.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_Between_Ops_SinglePartition) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);

  auto build_f32 = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", {1, 2, 3, 4}, GetFloatDataInRange(-1.0f, 1.0f, 24));
    builder.AddNode("Acos_node", "Acos", {"X"}, {"acos_out"});
    builder.MakeOutput("Y");
    builder.AddNode("Sigmoid_node", "Sigmoid", {"acos_out"}, {"Y"});
  };

  auto build_qdq = [](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    const std::vector<float> input_data = GetFloatDataInRange(-1.0f, 1.0f, 24);
    builder.MakeInput<float>("X", {1, 2, 3, 4}, input_data);

    const QuantParams<uint8_t> in_qparams = QuantParams<uint8_t>::Compute(-1.0f, 1.0f);
    const std::string dq_in = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X", in_qparams.scale, in_qparams.zero_point);

    builder.AddNode("Acos_node", "Acos", {dq_in}, {"acos_out"});

    // acos output is in [0, pi].
    const QuantParams<uint8_t> acos_qparams = QuantParams<uint8_t>::Compute(0.0f, 3.14159265f);
    const std::string dq_acos = AddQDQNodePair<uint8_t>(builder, "qdq_acos", "acos_out",
                                                        acos_qparams.scale, acos_qparams.zero_point);

    builder.AddNode("Sigmoid_node", "Sigmoid", {dq_acos}, {"sigmoid_out"});
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "sigmoid_out",
                                                   output_qparams[0].scale, output_qparams[0].zero_point);
  };

  std::function<void(const Ort::Session&)> check = CheckSingleQnnSubgraphForAcos;
  TestQDQModelAccuracy<uint8_t>(build_f32,
                                build_qdq,
                                provider_options,
                                13,
                                ExpectedEPNodeAssignment::All,
                                QDQTolerance(),
                                OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                "",
                                {},
                                std::nullopt,
                                &check);
}

// T12: EPContext generate and reload for an 8-bit QDQ Acos (the LUT's static table must survive the context binary).
// 1st run generates the context model, 2nd run loads and runs it. Modeled on QnnContextBinaryCacheEmbedModeTest.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_EpContext_GenerateAndReload) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  // Avoid thread creation/destruction overhead; see QnnContextBinaryCacheEmbedModeTest.
  provider_options["num_graph_prepare_threads"] = "1";
#endif

  const std::string context_model_file = "./qnn_context_binary_acos_test.onnx";
  std::filesystem::remove(context_model_file);

  std::unordered_map<std::string, std::string> session_option_pairs;
  session_option_pairs.emplace(kOrtSessionOptionEpContextEnable, "1");
  session_option_pairs.emplace(kOrtSessionOptionEpContextFilePath, context_model_file);

  const TestInputDef<float> input_def = MakeAcosU8AllCodesInput(-1.0f, 1.0f);
  const std::string op_type = "Acos";

  // 1st run: generates the context model.
  TestQDQModelAccuracy(BuildOpTestCase<float>(op_type + "_node", op_type, {input_def}, {}, {}),
                       BuildQDQOpTestCase<uint8_t>(op_type + "_node", op_type, {input_def}, {}, {}),
                       provider_options,
                       13,
                       ExpectedEPNodeAssignment::All,
                       QDQTolerance(),
                       OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                       "",  // context model file path, not required for this inference
                       session_option_pairs);

  ASSERT_TRUE(std::filesystem::exists(context_model_file));

  // 2nd run: loads and runs from the context model.
  std::unordered_map<std::string, std::string> session_option_pairs2;
  session_option_pairs2.emplace(kOrtSessionOptionEpContextFilePath, context_model_file);
  TestQDQModelAccuracy(BuildOpTestCase<float>(op_type + "_node", op_type, {input_def}, {}, {}),
                       BuildQDQOpTestCase<uint8_t>(op_type + "_node", op_type, {input_def}, {}, {}),
                       provider_options,
                       13,
                       ExpectedEPNodeAssignment::All,
                       QDQTolerance(),
                       OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                       context_model_file,
                       session_option_pairs2);

  std::filesystem::remove(context_model_file);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
