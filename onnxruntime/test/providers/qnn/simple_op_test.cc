// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "onnxruntime_c_api.h"
#if !defined(ORT_MINIMAL_BUILD)

#include <gsl/gsl>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "nlohmann/json.hpp"

#include "onnxruntime_session_options_config_keys.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

// Runs a non-QDQ model on the QNN CPU backend and compares output to CPU EP.
template <typename InputType = float>
static void RunOpTestOnCPU(const std::string& op_type,
                           const std::vector<TestInputDef<InputType>>& input_defs,
                           const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                           int opset_version,
                           ExpectedEPNodeAssignment expected_ep_assignment,
                           const std::string& op_domain = kOnnxDomain) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "cpu";
  provider_options["offload_graph_io_quantization"] = "0";

  RunQnnModelTest(BuildOpTestCase<InputType>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain),
                  provider_options,
                  opset_version,
                  EPVerificationParams{expected_ep_assignment});
}

template <typename InputType1, typename InputType2 = int64_t>
static void RunOpTestOnCPU(const std::string& op_type,
                           const std::vector<TestInputDef<InputType1>>& input_defs_1,
                           const std::vector<TestInputDef<InputType2>>& input_defs_2,
                           const std::vector<TestInputDef<InputType1>>& input_defs_3,
                           const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                           int opset_version,
                           ExpectedEPNodeAssignment expected_ep_assignment,
                           const std::string& op_domain = kOnnxDomain) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "cpu";
  provider_options["offload_graph_io_quantization"] = "0";

  RunQnnModelTest(BuildOpTestCase<InputType1, InputType2>(op_type + "_node", op_type, input_defs_1, input_defs_2, input_defs_3, attrs, op_domain),
                  provider_options,
                  opset_version,
                  EPVerificationParams{expected_ep_assignment});
}

static ProviderOptions MakeHtpIrDumpProviderOptions(const std::filesystem::path& dump_dir) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["skip_backend_op_validation"] = "1";
  provider_options["dump_qnn_ir_dlc"] = "1";
  provider_options["dump_qnn_ir_dlc_dir"] = dump_dir.string();
#if defined(_WIN32)
  provider_options["qnn_ir_backend_path"] = "QnnIr.dll";
#else
  provider_options["qnn_ir_backend_path"] = "libQnnIr.so";
#endif
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = dump_dir.string();
  return provider_options;
}

static void AssertGeluTensorShapeInQnnGraph(const std::filesystem::path& dump_dir,
                                            const std::vector<uint32_t>& expected_shape) {
  AssertOpInQnnGraph(dump_dir, "Gelu", 1);
  for (const auto& file : std::filesystem::directory_iterator(dump_dir)) {
    if (file.path().extension() != ".json" || file.path().stem().string().find("_tensor_log") != std::string::npos) {
      continue;
    }
    std::ifstream stream(file.path());
    const auto graph = nlohmann::json::parse(stream);
    for (const auto& node : graph["graph"]["nodes"]) {
      if (node["type"] == "Gelu") {
        AssertTensorShapeInQnnGraph(dump_dir, node["input_names"][0].get<std::string>(), expected_shape);
        AssertTensorShapeInQnnGraph(dump_dir, node["output_names"][0].get<std::string>(), expected_shape);
      }
    }
  }
}

// Match the slow post-layout form of SegFormer-Base's MLP GELUs: channels-first rank-3 GELU,
// followed by a sole [0, 2, 1] transpose and MatMul. Verify the HTP lowering with the IR backend.
TEST_F(QnnIRBackendTests, Rank3GeluWithTransposeConsumerIsFlattened) {
  const std::filesystem::path dump_dir = "Rank3GeluWithTransposeConsumerIsFlattened";
  std::filesystem::remove_all(dump_dir);
  ASSERT_TRUE(std::filesystem::create_directory(dump_dir));
  auto cleanup = gsl::finally([&dump_dir]() { std::filesystem::remove_all(dump_dir); });

  const ProviderOptions provider_options = MakeHtpIrDumpProviderOptions(dump_dir);

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(
      model, [](ModelTestBuilder& builder) {
        builder.MakeInput<float>("input", {1, 128, 16384}, GetFloatDataInRange(-1.0f, 1.0f, 128 * 16384));
        builder.MakeInitializer<float>("dense_weight", {128, 32}, GetFloatDataInRange(-0.1f, 0.1f, 128 * 32));

        const auto perm = builder.MakeIntsAttribute("perm", {0, 2, 1});
        builder.AddNode("gelu", "Gelu", {"input"}, {"gelu_channels_first"});
        builder.AddNode("transpose_out", "Transpose", {"gelu_channels_first"}, {"gelu_out"}, kOnnxDomain, {perm});
        builder.AddNode("dense", "MatMul", {"gelu_out", "dense_weight"}, {"output"});
        builder.MakeOutput<float>("output", std::vector<int64_t>{1, 16384, 32});
      },
      21);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  RegisterQnnEpLibrary(registered_ep_device, session_options, "QNNExecutionProvider", provider_options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);

  EXPECT_EQ(session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
            (std::vector<int64_t>{1, 16384, 32}));
  AssertGeluTensorShapeInQnnGraph(dump_dir, {16384, 128});
}

// A rank-3 GELU with a non-Transpose consumer does not exhibit the slow post-layout pattern.
// Keep its original rank instead of applying the targeted SegFormer workaround.
TEST_F(QnnIRBackendTests, Rank3GeluWithoutTransposeConsumerIsNotFlattened) {
  const std::filesystem::path dump_dir = "Rank3GeluWithoutTransposeConsumerIsNotFlattened";
  std::filesystem::remove_all(dump_dir);
  ASSERT_TRUE(std::filesystem::create_directory(dump_dir));
  auto cleanup = gsl::finally([&dump_dir]() { std::filesystem::remove_all(dump_dir); });

  const ProviderOptions provider_options = MakeHtpIrDumpProviderOptions(dump_dir);

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(
      model, [](ModelTestBuilder& builder) {
        builder.MakeInput<float>("input", {1, 2, 3}, GetFloatDataInRange(-1.0f, 1.0f, 6));
        builder.AddNode("gelu", "Gelu", {"input"}, {"gelu_out"});
        builder.AddNode("relu", "Relu", {"gelu_out"}, {"output"});
        builder.MakeOutput<float>("output", std::vector<int64_t>{1, 2, 3});
      },
      21);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  RegisterQnnEpLibrary(registered_ep_device, session_options, "QNNExecutionProvider", provider_options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);

  EXPECT_EQ(session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
            (std::vector<int64_t>{1, 2, 3}));
  AssertGeluTensorShapeInQnnGraph(dump_dir, {1, 2, 3});
}

// Builds: output = Add(x, DequantizeLinear(bias_q)), where bias_q is a constant initializer of type BiasQType with a
// per-tensor scale/zero-point. This is the standalone constant-DQ pattern (e.g. an int32 LSTM bias) whose DQ is not
// absorbed into a QDQ node group. x is a float graph input of shape [2] + bias_shape.
template <typename BiasQType>
static GetTestModelFn BuildConstBiasDQAddModel(const std::vector<int64_t>& bias_shape,
                                               const std::vector<BiasQType>& bias_q_data,
                                               float scale,
                                               BiasQType zero_point) {
  return [bias_shape, bias_q_data, scale, zero_point](ModelTestBuilder& builder) {
    std::vector<int64_t> x_shape{2};
    x_shape.insert(x_shape.end(), bias_shape.begin(), bias_shape.end());
    size_t num_x_elems = 1;
    for (int64_t dim : x_shape) {
      num_x_elems *= static_cast<size_t>(dim);
    }

    builder.MakeInput<float>("x", x_shape, GetFloatDataInRange(-1.0f, 1.0f, num_x_elems));
    builder.MakeInitializer<BiasQType>("bias_q", bias_shape, bias_q_data);
    builder.AddDequantizeLinearNode<BiasQType>("bias_dq", "bias_q", scale, zero_point, "bias_f32");
    builder.AddNode("add", "Add", {"x", "bias_f32"}, {"output"});
    builder.MakeOutput<float>("output", x_shape);
  };
}

// Returns n values (i - n/2) * step, i.e. a ramp that is negative for the first half.
static std::vector<int32_t> MakeInt32Ramp(size_t n, int32_t step) {
  std::vector<int32_t> data(n);
  for (size_t i = 0; i < n; ++i) {
    data[i] = (static_cast<int32_t>(i) - static_cast<int32_t>(n / 2)) * step;
  }
  return data;
}

// Runs a dump-only HTP IR-backend compile of Add(x, DQ(constant bias)) with CPU fallback disabled, then
// calls check_graph on the dumped QNN graph directory.
static void RunConstBiasDQAddIrTest(const std::string& dump_dir_name,
                                    const GetTestModelFn& build_model,
                                    const std::function<void(const std::filesystem::path&)>& check_graph) {
  const std::filesystem::path dump_dir = dump_dir_name;
  std::filesystem::remove_all(dump_dir);
  ASSERT_TRUE(std::filesystem::create_directory(dump_dir));
  auto cleanup = gsl::finally([&dump_dir]() { std::filesystem::remove_all(dump_dir); });

  const ProviderOptions provider_options = MakeHtpIrDumpProviderOptions(dump_dir);

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build_model, 21);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  RegisterQnnEpLibrary(registered_ep_device, session_options, "QNNExecutionProvider", provider_options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);

  check_graph(dump_dir);
}

// A DequantizeLinear over a constant initializer is folded to a static float tensor at compile time, so no
// Dequantize op is emitted. For int32 inputs (e.g. an LSTM bias) this matters because HTP's Dequantize has no
// SFIXED_POINT_32 input.
TEST_F(QnnIRBackendTests, ConstInt32DequantizeIsFolded) {
  RunConstBiasDQAddIrTest(
      "ConstInt32DequantizeIsFolded",
      BuildConstBiasDQAddModel<int32_t>({8}, MakeInt32Ramp(8, 1000), 1e-3f, 0),
      [](const std::filesystem::path& dump_dir) {
        AssertOpInQnnGraph(dump_dir, "Dequantize", 0);
        AssertOpInQnnGraph(dump_dir, "ElementWiseAdd", 1);
      });
}

// Constant 8-bit DequantizeLinear is folded too (non-zero zero-point).
TEST_F(QnnIRBackendTests, ConstInt8DequantizeIsFolded) {
  const std::vector<int8_t> bias_q = {-100, -50, -10, 0, 10, 50, 100, 120};
  RunConstBiasDQAddIrTest(
      "ConstInt8DequantizeIsFolded",
      BuildConstBiasDQAddModel<int8_t>({8}, bias_q, 0.05f, static_cast<int8_t>(2)),
      [](const std::filesystem::path& dump_dir) {
        AssertOpInQnnGraph(dump_dir, "Dequantize", 0);
        AssertOpInQnnGraph(dump_dir, "ElementWiseAdd", 1);
      });
}

// Constant 16-bit unsigned DequantizeLinear is folded too.
TEST_F(QnnIRBackendTests, ConstUInt16DequantizeIsFolded) {
  const std::vector<uint16_t> bias_q = {0, 100, 1000, 20000, 32768, 40000, 60000, 65535};
  RunConstBiasDQAddIrTest(
      "ConstUInt16DequantizeIsFolded",
      BuildConstBiasDQAddModel<uint16_t>({8}, bias_q, 1e-3f, static_cast<uint16_t>(32768)),
      [](const std::filesystem::path& dump_dir) {
        AssertOpInQnnGraph(dump_dir, "Dequantize", 0);
        AssertOpInQnnGraph(dump_dir, "ElementWiseAdd", 1);
      });
}

// Test float DepthToSpace on the QNN CPU backend.
// TODO: Flaky test tails often.
// Value of: expected_tensor.DataAsSpan<float>()
// Expected: contains 16 values, where each value and its corresponding value in 16-byte object
// <10-00 00-00 00-00 00-00 40-00 23-D1 82-02 00-00> are an almost-equal pair
// Actual: 16-byte object <10-00 00-00 00-00 00-00 40-00 12-D1 82-02 00-00>, where the value pair (2, 0.1) at
// index #2 don't match, which is -1.9 from 2
//
// If/when fixed, enable QNN EP in cpu test TensorOpTest.SpaceToDepthTest_1
// fixed by QNN 2.32
TEST_F(QnnCPUBackendTests, SpaceToDepth_Flaky) {
  std::vector<float> X =
      {0.0f, 0.1f, 0.2f, 0.3f,
       1.0f, 1.1f, 1.2f, 1.3f,

       2.0f, 2.1f, 2.2f, 2.3f,
       3.0f, 3.1f, 3.2f, 3.3f};

  for (size_t i = 0; i < 4; i++) {
    RunOpTestOnCPU("SpaceToDepth",
                   {TestInputDef<float>({1, 2, 2, 4}, false, X)},
                   {test::MakeAttribute("blocksize", static_cast<int64_t>(2))},
                   7,
                   ExpectedEPNodeAssignment::All);
  }
}

// Value of: expected_tensor.DataAsSpan<float>()
// Expected: contains 108 values, where each value and its corresponding value in 16-byte object
// <6C-00 00-00 00-00 00-00 40-00 23-BB 0E-02 00-00> are an almost-equal pair
// Actual: 16-byte object <6C-00 00-00 00-00 00-00 40-00 12-BB 0E-02 00-00>, where the value pair (18, 1)
// at index #2 don't match, which is -17 from 18
//
// If/when fixed, enable QNN EP in cpu test TensorOpTest.SpaceToDepthTest_2
// fixed by QNN 2.32
TEST_F(QnnCPUBackendTests, SpaceToDepth_Flaky2) {
  const std::vector<float> X = {
      0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.,
      11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21.,
      22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
      33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43.,
      44., 45., 46., 47., 48., 49., 50., 51., 52., 53., 54.,
      55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
      66., 67., 68., 69., 70., 71., 72., 73., 74., 75., 76.,
      77., 78., 79., 80., 81., 82., 83., 84., 85., 86., 87.,
      88., 89., 90., 91., 92., 93., 94., 95., 96., 97., 98.,
      99., 100., 101., 102., 103., 104., 105., 106., 107.};

  for (size_t i = 0; i < 4; i++) {
    RunOpTestOnCPU("SpaceToDepth",
                   {TestInputDef<float>({2, 3, 3, 6}, false, X)},
                   {test::MakeAttribute("blocksize", static_cast<int64_t>(3))},
                   7,
                   ExpectedEPNodeAssignment::All);
  }
}

// Test f32 Relu on the CPU backend.
// TODO: When this is fixed, enable ActivationOpTest.Relu test in cpu/activation/activation_op_test tests.
// Disabled because QNN SDK 2.17 Relu treats inf as FLT_MAX.
// Log: the value pair (inf, 3.40282347e+38) at index #12 don't match
TEST_F(QnnCPUBackendTests, DISABLED_UnaryOp_Relu) {
  std::vector<float> input_data{-1.0f, 0, 1.0f,
                                100.0f, -100.0f, 1000.0f, -1000.0f,
                                FLT_MIN, FLT_MIN / 10, -FLT_MIN / 10,
                                FLT_MAX, -FLT_MAX, std::numeric_limits<float>::infinity()};
  RunOpTestOnCPU("Relu",
                 {TestInputDef<float>({13}, false, input_data)},
                 {},
                 14,
                 ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, UnaryOp_Softplus) {
  RunOpTestOnCPU("Softplus",
                 {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                 {},
                 14,
                 ExpectedEPNodeAssignment::All);
}

// Rank > 4D is supported on CPU (no HTP rank constraint).
TEST_F(QnnCPUBackendTests, UnaryOp_Softplus_Rank5) {
  RunOpTestOnCPU("Softplus",
                 {TestInputDef<float>({1, 2, 3, 4, 5}, false, GetFloatDataInRange(-10.0f, 10.0f, 120))},
                 {},
                 14,
                 ExpectedEPNodeAssignment::All);
}

// Variadic (>2 input) float Sum on the QNN CPU backend (non-quantized fold branch).
TEST_F(QnnCPUBackendTests, VariadicOp_Sum_3Inputs) {
  RunOpTestOnCPU("Sum",
                 {TestInputDef<float>({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8)),
                  TestInputDef<float>({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8)),
                  TestInputDef<float>({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8))},
                 {},
                 13,
                 ExpectedEPNodeAssignment::All);
}

// 2-input float Sum regression: n==2 shares the same variadic helper path as n>2.
TEST_F(QnnCPUBackendTests, VariadicOp_Sum_2Inputs) {
  RunOpTestOnCPU("Sum",
                 {TestInputDef<float>({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8)),
                  TestInputDef<float>({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8))},
                 {},
                 13,
                 ExpectedEPNodeAssignment::All);
}

// Variadic float Sum with mixed-rank broadcasting: {2,3,4},{4},{3,1} -> {2,3,4}.
TEST_F(QnnCPUBackendTests, VariadicOp_Sum_3Inputs_BroadcastMixedRank) {
  RunOpTestOnCPU("Sum",
                 {TestInputDef<float>({2, 3, 4}, false, GetFloatDataInRange(-10.0f, 10.0f, 24)),
                  TestInputDef<float>({4}, false, GetFloatDataInRange(-10.0f, 10.0f, 4)),
                  TestInputDef<float>({3, 1}, false, GetFloatDataInRange(-10.0f, 10.0f, 3))},
                 {},
                 13,
                 ExpectedEPNodeAssignment::All);
}

// Variadic int64 Max with an int64 graph output on the QNN CPU backend.
TEST_F(QnnCPUBackendTests, VariadicOp_Max_3Inputs_Int64Output) {
  RunOpTestOnCPU<int64_t>("Max",
                          {TestInputDef<int64_t>({1, 2, 2, 2}, false, {-4, 7, 0, 3, 9, -2, 5, 1}),
                           TestInputDef<int64_t>({1, 2, 2, 2}, false, {6, -1, 2, 8, -5, 4, 0, 7}),
                           TestInputDef<int64_t>({1, 2, 2, 2}, false, {1, 3, -8, 2, 0, 6, -3, 9})},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
}

// Variadic int64 Min with an int64 graph output on the QNN CPU backend.
TEST_F(QnnCPUBackendTests, VariadicOp_Min_3Inputs_Int64Output) {
  RunOpTestOnCPU<int64_t>("Min",
                          {TestInputDef<int64_t>({1, 2, 2, 2}, false, {-4, 7, 0, 3, 9, -2, 5, 1}),
                           TestInputDef<int64_t>({1, 2, 2, 2}, false, {6, -1, 2, 8, -5, 4, 0, 7}),
                           TestInputDef<int64_t>({1, 2, 2, 2}, false, {1, 3, -8, 2, 0, 6, -3, 9})},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
}

// Verifies QNN_OP_HARD_SWISH computes x * clip((x+3)/6, 0, 1), not HardSigmoid.
TEST_F(QnnCPUBackendTests, UnaryOp_HardSwish) {
  RunOpTestOnCPU("HardSwish",
                 {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                 {},
                 14,
                 ExpectedEPNodeAssignment::All);
}

// Test float HardSwish on the QNN HTP backend.
TEST_F(QnnHTPBackendTests, UnaryOp_HardSwish_FP32) {
  QNN_SKIP_TEST_ON_ARM64("Fails on ARM64/AARCH64");
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  RunQnnModelTest(BuildOpTestCase<float>("HardSwish_node", "HardSwish",
                                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                                         {}, {}),
                  provider_options,
                  14,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.004f)});
}

TEST_F(QnnCPUBackendTests, Concat_EmptyInput) {
  RunOpTestOnCPU("Concat",
                 {TestInputDef<float>({1, 3, 4, 4}, false, -10.0f, 10.0f),
                  TestInputDef<float>({1, 0, 4, 4}, false, {})},
                 {test::MakeAttribute("axis", static_cast<int64_t>(1))},
                 13,
                 ExpectedEPNodeAssignment::All);
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

// Tests the accuracy of a QDQ model on QNN EP by comparing to CPU EP, which runs both the fp32 model
// and the QDQ model.
template <typename InputQType = uint8_t>
static void RunQDQOpTest(const std::string& op_type,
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
                       BuildQDQOpTestCase<InputQType>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain, use_contrib_qdq),
                       provider_options,
                       opset_version,
                       expected_ep_assignment,
                       tolerance);
}
// Tests the accuracy of a QDQ model with indices inputs on QNN EP by comparing to CPU EP, which runs
// both the fp32 model and the QDQ model.
template <typename InputQType = uint8_t, typename InputType2 = int64_t>
static void RunQDQOpTest(const std::string& op_type,
                         const std::vector<TestInputDef<float>>& input_defs_1,
                         const std::vector<TestInputDef<InputType2>>& input_defs_2,
                         const std::vector<TestInputDef<float>>& input_defs_3,
                         const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                         int opset_version,
                         ExpectedEPNodeAssignment expected_ep_assignment,
                         const std::string& op_domain = kOnnxDomain,
                         bool use_contrib_qdq = false,
                         QDQTolerance tolerance = QDQTolerance(),
                         bool combine_quant_inputs_qparams = false) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestQDQModelAccuracy(BuildOpTestCase<float, InputType2>(op_type + "_node", op_type, input_defs_1, input_defs_2, input_defs_3, attrs, op_domain),
                       BuildQDQOpTestCase<InputQType, InputType2>(op_type + "_node", op_type, input_defs_1, input_defs_2, input_defs_3, attrs,
                                                                  op_domain, use_contrib_qdq, combine_quant_inputs_qparams),
                       provider_options,
                       opset_version,
                       expected_ep_assignment,
                       tolerance);
}

// Runs a non-QDQ model on HTP and compares output to CPU EP.
template <typename InputType = float>
static void RunOpTest(const std::string& op_type,
                      const std::vector<TestInputDef<InputType>>& input_defs,
                      const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                      int opset_version,
                      ExpectedEPNodeAssignment expected_ep_assignment,
                      const std::string& op_domain = kOnnxDomain,
                      float fp32_abs_err = 1e-5f,
                      bool enable_htp_fp16_precision = false,
                      [[maybe_unused]] std::optional<std::string> soc_model = std::nullopt) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  if (enable_htp_fp16_precision) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
#if defined(__linux__) && !defined(__aarch64__)
    provider_options["soc_model"] = soc_model.has_value() ? *soc_model : std::to_string(QNN_SOC_MODEL_SM8850);
#endif
    provider_options["enable_htp_fp16_precision"] = "1";
  }

  // Runs model with a Q/DQ binary op and compares the outputs of the CPU and QNN EPs.
  RunQnnModelTest(BuildOpTestCase<InputType>(op_type + "_node", op_type, input_defs, {}, attrs, op_domain),
                  provider_options,
                  opset_version,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err)});
}

// Runs a non-QDQ model with indices inputs (int64) on HTP and compares output to CPU EP.
template <typename InputType1, typename InputType2 = int64_t>
static void RunOpTest(const std::string& op_type,
                      const std::vector<TestInputDef<InputType1>>& input_defs_1,
                      const std::vector<TestInputDef<InputType2>>& input_defs_2,
                      const std::vector<TestInputDef<InputType1>>& input_defs_3,
                      const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                      int opset_version,
                      ExpectedEPNodeAssignment expected_ep_assignment,
                      const std::string& op_domain = kOnnxDomain,
                      float fp32_abs_err = 1e-5f,
                      bool enable_htp_fp16_precision = false) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  if (enable_htp_fp16_precision) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
#if defined(__linux__) && !defined(__aarch64__)
    provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
    provider_options["enable_htp_fp16_precision"] = "1";
  }

  // Runs model with a Q/DQ binary op and compares the outputs of the CPU and QNN EPs.
  RunQnnModelTest(BuildOpTestCase<InputType1, InputType2>(op_type + "_node", op_type, input_defs_1, input_defs_2, input_defs_3, attrs, op_domain),
                  provider_options,
                  opset_version,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err)});
}

// Runs an FP16 model on the QNN HTP backend and compares QNN EP's accuracy to CPU EP.
static void RunFP16OpTest(const std::string& op_type,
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
  auto model_fp16_fn = BuildOpTestCase<Ort::Float16_t>(op_type + "_node", op_type, input_fp16_defs, {}, attrs, op_domain);

  TestFp16ModelAccuracy(model_fp32_fn,
                        model_fp16_fn,
                        provider_options,
                        opset_version,
                        expected_ep_assignment,
                        tolerance);
}

// Test Concat with empty input
TEST_F(QnnHTPBackendTests, Concat_EmptyInput) {
  RunOpTest("Concat",
            {TestInputDef<float>({1, 3, 4, 4}, false, -10.0f, 10.0f),
             TestInputDef<float>({1, 0, 4, 4}, false, {})},
            {test::MakeAttribute("axis", static_cast<int64_t>(1))},
            13,
            ExpectedEPNodeAssignment::All);
}

// Test Concat with empty initializer
TEST_F(QnnHTPBackendTests, Concat_EmptyInitializer) {
  RunOpTest("Concat",
            {TestInputDef<float>({1, 3, 4, 4}, false, -10.0f, 10.0f),
             TestInputDef<float>({1, 0, 4, 4}, true, {})},  // true makes this an initializer
            {test::MakeAttribute("axis", static_cast<int64_t>(1))},
            13,
            ExpectedEPNodeAssignment::All);
}

// Variadic QDQ Sum with mixed-rank broadcasting on the QNN HTP backend: {2,3,4},{4},{3,1} -> {2,3,4}.
TEST_F(QnnHTPBackendTests, VariadicOp_Sum_3Inputs_BroadcastMixedRank_U8) {
  RunQDQOpTest<uint8_t>("Sum",
                        {TestInputDef<float>({2, 3, 4}, false, GetFloatDataInRange(-10.0f, 10.0f, 24)),
                         TestInputDef<float>({4}, false, GetFloatDataInRange(-10.0f, 10.0f, 4)),
                         TestInputDef<float>({3, 1}, false, GetFloatDataInRange(-10.0f, 10.0f, 3))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test the accuracy of QDQ Sigmoid.
TEST_F(QnnHTPBackendTests, UnaryOp_Sigmoid) {
  RunQDQOpTest<uint8_t>("Sigmoid",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ Sigmoid.
TEST_F(QnnHTPBackendTests, UnaryOp_Sigmoid_U16) {
  RunQDQOpTest<uint16_t>("Sigmoid",
                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use MS domain Q/DQ ops
}

TEST_F(QnnHTPBackendTests, UnaryOp_Swish_FP16) {
  RunFP16OpTest("Swish",
                {TestInputDef<float>({7}, false, {-4.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f})},
                {},
                24,
                ExpectedEPNodeAssignment::All,
                kOnnxDomain,
                0.01f);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Swish_QDQ_U8) {
  RunQDQOpTest<uint8_t>("Swish",
                        {TestInputDef<float>({7}, false, {-10.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f})},
                        {},
                        24,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Swish_QDQ_U16) {
  RunQDQOpTest<uint16_t>("Swish",
                         {TestInputDef<float>({7}, false, {-10.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f})},
                         {},
                         24,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);
}

// Test the accuracy of QDQ Tanh.
TEST_F(QnnHTPBackendTests, UnaryOp_Tanh) {
  RunQDQOpTest<uint8_t>("Tanh",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Tan_fp) {
  QNN_SKIP_TEST_ON_ARM64("Accuracy drop is high on ARM64/AARCH64");
  RunOpTest<float>("Tan",
                   {TestInputDef<float>({1, 2, 3}, false, {0.1f, 0.5f, 1.0f, -0.5f, 0.3f, -1.0f})},
                   {},
                   13,
                   ExpectedEPNodeAssignment::All,
                   kOnnxDomain,
                   1E-05,
                   true,
                   std::to_string(QNN_SOC_MODEL_SM8350)  // This test fails with QNN_SOC_MODEL_SM8850 due to a known HTP issue
  );
}

// Check that QNN compiles DQ -> Tan -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Tan_QDQ_U8) {
  RunQDQOpTest<uint8_t>("Tan",
                        {TestInputDef<float>({1, 2, 3}, false, -1.0f, 1.0f)},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ Tan.
TEST_F(QnnHTPBackendTests, UnaryOp_Tan_QDQ_U16) {
  RunQDQOpTest<uint16_t>("Tan",
                         {TestInputDef<float>({1, 2, 3}, false, -1.0f, 1.0f)},
                         {},
                         11,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Tan op domain
                         true);        // Use com.microsoft Q/DQ op domains
}

// disabled for QNN 2.28.0.241029 backendValidateOpConfig failed
// still fails on QNN 2.28.2 and QNN 2.30.0
// QnnDsp <E> [4294967295] has incorrect Value -32768, expected equal to 0.
// QnnDsp <V> validateNativeOps node_token_6:qti.aisw:Tanh htp op validator failed 3110
// QnnDsp <V> registered validator failed => 3110
// QnnDsp <E> QnnBackend_validateOpConfig failed 3110
// QnnDsp <V> Wake up free backend (id: 1)'s thread(s)
// QnnDsp <E> Failed to validate op node_token_6 with error 0xc26
// Tests accuracy of 16-bit QDQ Tanh.
//
// We now skip QNN validation as a workaround for QNN SDK 2.28.0 to 2.30.0
TEST_F(QnnHTPBackendTests, UnaryOp_Tanh_U16) {
  RunQDQOpTest<uint16_t>("Tanh",
                         {TestInputDef<float>({1, 2, 64}, false, GetFloatDataInRange(-10.0f, 10.0f, 128))},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use MS domain Q/DQ ops
}

// Check that QNN compiles DQ -> Gelu -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Gelu) {
  RunQDQOpTest<uint8_t>("Gelu",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All,
                        kMSDomain);  // GeLu is a contrib op.
}

// Tests accuracy of 16-bit QDQ GeLu.
// TODO(adrianlizarraga): Inaccuracy detected for output 'output', element 5.
// Output quant params: scale=0.00015259021893143654, zero_point=0.
// Expected val: 10
// QNN QDQ val: 9.997406005859375 (err 0.002593994140625)
// CPU QDQ val: 9.999847412109375 (err 0.000152587890625)
TEST_F(QnnHTPBackendTests, UnaryOp_Gelu_U16) {
  const std::vector<float> input_data = {-10.0f, -8.4f, 0.0f, 4.3f, 7.1f, 10.0f};
  RunQDQOpTest<uint16_t>("Gelu",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         11,
                         ExpectedEPNodeAssignment::All,
                         kMSDomain,  // GeLu is a contrib op.
                         true);      // Use MS domain Q/DQ ops.
}

// Check that QNN compiles DQ -> Elu -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Elu) {
  RunQDQOpTest<uint8_t>("Elu",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ Elu.
// TODO(adrianlizarraga): Re-enable. This works on QNN SDK 2.14.1!
// Inaccuracy detected for output 'output', element 1.
// Output quant params: scale=0.00011093531065853313, zero_point=8992.
// Expected val: -0.99751651287078857
// QNN QDQ val: 6.2726154327392578 (err 7.2701320648193359)
// CPU QDQ val: -0.99753034114837646 (err 1.3828277587890625e-05)
// Issue fixed in 2.30
TEST_F(QnnHTPBackendTests, UnaryOp_Elu_U16) {
  RunQDQOpTest<uint16_t>("Elu",
                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                         {},
                         11,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);
}

// Tests accuracy of QDQ Relu
// TODO: Relu does not set negative values to zero!
// Could be due to ORT's ReluQuantFusion!
//
// Inaccuracy detected for output 'output', element 0.
// Output quant params: scale=0.039215687662363052, zero_point=0.
// Expected val: 0
// QNN QDQ val: -10 (err 10)
// CPU QDQ val: 0 (err 0)
TEST_F(QnnHTPBackendTests, UnaryOp_Relu) {
  RunQDQOpTest<uint8_t>("Relu",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        14,
                        ExpectedEPNodeAssignment::All);
}

// Returns true if at least one QNN JSON graph file exists in `dump_dir`. Used to skip graph
// assertions when the test was not executed (e.g., FP32 HTP unavailable on this architecture and
// no JSON dump is produced).
static bool HasQnnJsonGraph(const std::filesystem::path& dump_dir) {
  if (!std::filesystem::exists(dump_dir)) return false;
  for (const auto& entry : std::filesystem::directory_iterator{dump_dir}) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log") == std::string::npos) {
      return true;
    }
  }
  return false;
}

TEST_F(QnnHTPBackendTests, UnaryOp_Swish_QnnGraph) {
  const std::filesystem::path json_qnn_graph_dir = "UnaryOp_Swish_QnnGraph";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup =
      gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  const std::vector<TestInputDef<float>> input_defs = {
      TestInputDef<float>({7}, false, {-10.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f})};
  TestQDQModelAccuracy(BuildOpTestCase<float>("Swish_node", "Swish", input_defs, {}, {}),
                       BuildQDQOpTestCase<uint8_t>("Swish_node", "Swish", input_defs, {}, {}),
                       provider_options,
                       24,
                       ExpectedEPNodeAssignment::All);

  if (!HasQnnJsonGraph(json_qnn_graph_dir)) {
    return;
  }

  AssertOpInQnnGraph(json_qnn_graph_dir, "Sigmoid", 1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "ElementWiseMultiply", 1);
}

// Builds a QDQ model and asserts the op emits as its dedicated fine-grained QNN op name.
static void RunDedicatedOpTypeTest(const std::filesystem::path& json_qnn_graph_dir,
                                   const std::string& op_type,
                                   const std::string& expected_qnn_op_name) {
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup =
      gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  std::vector<TestInputDef<float>> input_defs = {
      TestInputDef<float>({1, 2, 2, 2}, /*is_initializer=*/false, -1.0f, 1.0f)};
  TestQDQModelAccuracy(BuildOpTestCase<float>(op_type + "_node", op_type, input_defs, {}, {}),
                       BuildQDQOpTestCase<uint8_t>(op_type + "_node", op_type, input_defs, {}, {}),
                       provider_options,
                       /*opset_version=*/13,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  if (!HasQnnJsonGraph(json_qnn_graph_dir)) {
    return;
  }

  AssertOpInQnnGraph(json_qnn_graph_dir, expected_qnn_op_name, /*count=*/1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "ElementWiseNeuron", /*count=*/0);
}

// Relu/Sigmoid/Tanh/Elu each map to their dedicated fine-grained QNN op.
TEST_F(QnnHTPBackendTests, DedicatedOpType_Relu) {
  RunDedicatedOpTypeTest("DedicatedOpType_Relu", "Relu", "Relu");
}

TEST_F(QnnHTPBackendTests, DedicatedOpType_Sigmoid) {
  RunDedicatedOpTypeTest("DedicatedOpType_Sigmoid", "Sigmoid", "Sigmoid");
}

TEST_F(QnnHTPBackendTests, DedicatedOpType_Tanh) {
  RunDedicatedOpTypeTest("DedicatedOpType_Tanh", "Tanh", "Tanh");
}

TEST_F(QnnHTPBackendTests, DedicatedOpType_Elu) {
  RunDedicatedOpTypeTest("DedicatedOpType_Elu", "Elu", "Elu");
}

TEST_F(QnnHTPBackendTests, UnaryOp_Softplus_U8) {
  RunQDQOpTest<uint8_t>("Softplus",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        14,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Softplus_U16) {
  RunQDQOpTest<uint16_t>("Softplus",
                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                         {},
                         14,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);
}

// Check that QNN fuses DQ -> Softplus -> Q into a single quantized ElementWiseNeuron op,
// instead of leaving Softplus running as unfused float32 bracketed by its own Quantize/
// Dequantize pair. With offload_graph_io_quantization=0, the graph's Q/DQ input and output
// boundary nodes are always present (1 Quantize + 1 Dequantize) even when fused; an extra
// pair beyond that indicates Softplus itself failed to fuse.
// Regression test for Softplus being missing from the QDQ-fusion selector's unary_ops
// allowlist even though the op-builder fully supports quantized Softplus.
TEST_F(QnnHTPBackendTests, NeuronOpType_Softplus) {
  const std::filesystem::path json_qnn_graph_dir = "NeuronOpType_Softplus";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup =
      gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  std::vector<TestInputDef<float>> input_defs = {
      TestInputDef<float>({1, 2, 2, 2}, /*is_initializer=*/false, -1.0f, 1.0f)};
  TestQDQModelAccuracy(BuildOpTestCase<float>("Softplus_node", "Softplus", input_defs, {}, {}),
                       BuildQDQOpTestCase<uint8_t>("Softplus_node", "Softplus", input_defs, {}, {}),
                       provider_options,
                       /*opset_version=*/14,
                       /*expected_ep_assignment=*/ExpectedEPNodeAssignment::All);

  if (!HasQnnJsonGraph(json_qnn_graph_dir)) {
    return;
  }

  AssertOpInQnnGraph(json_qnn_graph_dir, "ElementWiseNeuron", /*count=*/1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Quantize", /*count=*/1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Dequantize", /*count=*/1);
}

// Check that QNN compiles DQ -> HardSwish -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_HardSwish) {
  RunQDQOpTest<uint8_t>("HardSwish",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        14,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ HardSwish
TEST_F(QnnHTPBackendTests, UnaryOp_HardSwish_U16) {
  const std::vector<float> input_data = {-10.0f, -8.4f, 0.0f, 4.3f, 7.1f, 10.0f};
  RunQDQOpTest<uint16_t>("HardSwish",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         14,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);
}

// Check that QNN compiles DQ -> Atan -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Atan) {
  RunQDQOpTest<uint8_t>("Atan",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        14,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ Atan
// TODO(adrianlizarraga): Inaccuracy detected for output 'output', element 1.
// Output quant params: scale=4.4895936298416927e-05, zero_point=32768.
// Expected val: -1.4219063520431519
// QNN QDQ val: -1.4220787286758423 (err 0.00017237663269042969)
// CPU QDQ val: -1.4218991994857788 (err 7.152557373046875e-06)
TEST_F(QnnHTPBackendTests, UnaryOp_Atan_U16) {
  const std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 6);
  RunQDQOpTest<uint16_t>("Atan",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         14,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Atan domain
                         true);        // Q/DQ op domain is com.microsoft
}

// Check that QNN compiles DQ -> Asin -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Asin) {
  RunQDQOpTest<uint8_t>("Asin",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-0.5, 0.5, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Check that QNN compiles DQ -> Sign -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Sign) {
  RunQDQOpTest<uint8_t>("Sign",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ Sign
TEST_F(QnnHTPBackendTests, UnaryOp_Sign_U16) {
  const std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 6);
  RunQDQOpTest<uint16_t>("Sign",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Sign op domain
                         true);        // Use com.microsoft Q/DQ op domains
}

// Check that QNN compiles DQ -> Sin -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Sin) {
  RunQDQOpTest<uint8_t>("Sin",
                        {TestInputDef<float>({1, 2, 3}, false, -3.14159f, 3.14159f)},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Check that QNN compiles DQ -> Cos -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Cos) {
  RunQDQOpTest<uint8_t>("Cos",
                        {TestInputDef<float>({1, 2, 3}, false, {-3.14159f, -1.5f, -0.5f, 0.0f, 1.5, 3.14159f})},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Check that QNN compiles DQ -> Cos -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Cos_InaccurateFixed) {
  RunQDQOpTest<uint8_t>("Cos",
                        {TestInputDef<float>({1, 2, 3}, false, {-3.14159f, -1.88436f, -0.542863f, 0.0f, 1.05622f, 3.14159f})},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Check that QNN compiles DQ -> Log -> Q as a single unit.
// Use an input of rank 3.
TEST_F(QnnHTPBackendTests, UnaryOp_Log) {
  RunQDQOpTest<uint8_t>("Log",
                        {TestInputDef<float>({1, 2, 3}, false, {3.14159f, 100.88436f, 10.542863f, 9.1f, 1.05622f, 3.14159f})},
                        {},
                        11, ExpectedEPNodeAssignment::All);
}

// Test accuracy of 8-bit QDQ Exp
TEST_F(QnnHTPBackendTests, UnaryOp_Exp) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 6);
  RunQDQOpTest<uint8_t>("Exp",
                        {TestInputDef<float>({1, 2, 3}, false, input_data)},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of 8-bit QDQ Sqrt
TEST_F(QnnHTPBackendTests, UnaryOp_Sqrt) {
  std::vector<float> input_data = GetFloatDataInRange(0.0f, 20.0f, 9);
  RunQDQOpTest<uint8_t>("Sqrt",
                        {TestInputDef<float>({1, 3, 3}, false, input_data)},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of 8-bit QDQ Neg
TEST_F(QnnHTPBackendTests, UnaryOp_Neg) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 6);
  RunQDQOpTest<uint8_t>("Neg",
                        {TestInputDef<float>({1, 2, 3}, false, input_data)},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test Not operator on HTP backend.
TEST_F(QnnHTPBackendTests, UnaryOp_Not) {
  RunOpTest<bool>("Not",
                  {TestInputDef<bool>({1, 4}, false, {false, false, true, true})},
                  {},
                  17,
                  ExpectedEPNodeAssignment::All);
}

// Test accuracy of 8-bit QDQ Round
TEST_F(QnnHTPBackendTests, UnaryOp_Round) {
  std::vector<float> input_data = GetFloatDataInRange(-9.0f, 9.0f, 6);
  RunQDQOpTest<uint8_t>("Round",
                        {TestInputDef<float>({1, 2, 3}, false, input_data)},
                        {},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Tests accuracy of 16-bit QDQ Log
TEST_F(QnnHTPBackendTests, UnaryOp_Log_U16) {
  const std::vector<float> input_data = GetFloatDataInRange(1.0f, 128.0f, 6);
  RunQDQOpTest<uint16_t>("Log",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         11,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Log op domain
                         true);        // Use com.microsoft domain for Q/DQ ops
}

// Test accuracy of QDQ Abs op.
TEST_F(QnnHTPBackendTests, UnaryOp_Abs) {
  RunQDQOpTest<uint8_t>("Abs",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of 16-bit QDQ Abs op.
TEST_F(QnnHTPBackendTests, UnaryOp_Abs_U16) {
  const std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 6);
  RunQDQOpTest<uint16_t>("Abs",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Abs op's domain
                         true);        // Use com.microsoft domain for Q/DQ ops
}

// Broken on v79 and v81 devices:
// Inaccuracy detected for output 'output_0', element 0
// output_range=24, tolerance=0.40000000596046448%.
// Expected val (f32@CPU_EP): -12
// qdq@QNN_EP val: -11.011764526367188 (err: 0.9882354736328125, err/output_range: 4.1176481246948242%)
// qdq@CPU_EP val: -12.047059059143066 (err: 0.047059059143066406, err/output_range: 0.19607941806316376%)
// abs(qdq@QNN_EP - qdq@CPU_EP) / output_range = 3.9215683937072754%
// V79+ HTP can resolve quantization half-way cases differently from V73.
// Adjust tolerance for boundary unsigned 8-bit (U8) quantization levels.
// Test accuracy of QDQ Ceil op.
TEST_F(QnnHTPBackendTests, UnaryOp_Ceil) {
  const std::vector<float> input_data = GetFloatDataInRange(-12.0f, 12.0f, 6);
  RunQDQOpTest<uint8_t>("Ceil",
                        {TestInputDef<float>({1, 2, 3}, false, input_data)},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All,
                        kOnnxDomain,
                        false,
                        GetV79OrLaterTieRoundingTolerance(11));
}

// Test accuracy of 16-bit QDQ Ceil op.
// TODO(adrianlizarraga): Fails in QNN SDK 2.21 (linux). On Windows ARM64, fails in QNN SDK 2.19.
//
// input: [-12.0, -7.199, -2.399, 2.4, 7.2, 12.0]
// CPU EP f32 model output: [-12.0, -7.0, -2.0, 3.0, 8.0, 12.0]
// CPU EP qdq model output: [-12.0, -6.99, -1.99, 3.0, 8.0, 11.99]
// QNN EP qdq model output: [-11.0 (WRONG), -7.0, -2.0, 2.99, 8.0, 11.99]
// Issue fixed in 2.30
TEST_F(QnnHTPBackendTests, UnaryOp_Ceil_U16) {
  const std::vector<float> input_data = GetFloatDataInRange(-12.0f, 12.0f, 6);
  RunQDQOpTest<uint16_t>("Ceil",
                         {TestInputDef<float>({1, 2, 3}, false, input_data)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Ceil op's domain
                         true);        // Use com.microsoft domain for Q/DQ ops
}

// Test QDQ Floor op.
TEST_F(QnnHTPBackendTests, UnaryOp_Floor) {
  const std::vector<float> input_data = GetFloatDataInRange(-12.0f, 12.0f, 6);
  RunQDQOpTest<uint8_t>("Floor",
                        {TestInputDef<float>({1, 2, 3}, false, input_data)},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test QDQ DepthToSpace.
TEST_F(QnnHTPBackendTests, DepthToSpaceOp_CRD) {
  const std::vector<float> X = {0., 1., 2.,
                                3., 4., 5.,
                                9., 10., 11.,
                                12., 13., 14.,
                                18., 19., 20.,
                                21., 22., 23.,
                                27., 28., 29.,
                                30., 31., 32.};
  RunQDQOpTest<uint8_t>("DepthToSpace",
                        {TestInputDef<float>({1, 4, 2, 3}, false, X)},
                        {test::MakeAttribute("blocksize", static_cast<int64_t>(2)),
                         test::MakeAttribute("mode", "CRD")},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ DepthToSpace.
TEST_F(QnnHTPBackendTests, DepthToSpaceOp_U16_CRD) {
  const std::vector<float> X = {0., 1., 2.,
                                3., 4., 5.,
                                9., 10., 11.,
                                12., 13., 14.,
                                18., 19., 20.,
                                21., 22., 23.,
                                27., 28., 29.,
                                30., 31., 32.};
  RunQDQOpTest<uint16_t>("DepthToSpace",
                         {TestInputDef<float>({1, 4, 2, 3}, false, X)},
                         {test::MakeAttribute("blocksize", static_cast<int64_t>(2)),
                          test::MakeAttribute("mode", "CRD")},
                         11,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Op's domain
                         true);        // Use com.microsoft domain for Q/DQ ops
}

// Test QDQ DepthToSpace.
TEST_F(QnnHTPBackendTests, DepthToSpaceOp_DCR) {
  const std::vector<float> X = {0., 1., 2.,
                                3., 4., 5.,
                                9., 10., 11.,
                                12., 13., 14.,
                                18., 19., 20.,
                                21., 22., 23.,
                                27., 28., 29.,
                                30., 31., 32.};
  RunQDQOpTest<uint8_t>("DepthToSpace",
                        {TestInputDef<float>({1, 4, 2, 3}, false, X)},
                        {test::MakeAttribute("blocksize", static_cast<int64_t>(2)),
                         test::MakeAttribute("mode", "DCR")},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Test QDQ DepthToSpace with quantized tensor input (Conv -> Q -> DepthToSpace -> DQ,
// as in quantized super-resolution models). The standalone node must carry the input
// quantization to its output.
TEST_F(QnnHTPBackendTests, DepthToSpaceOp_QuantizedInput_CRD) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  const std::vector<float> X = {0., 1., 2.,
                                3., 4., 5.,
                                9., 10., 11.,
                                12., 13., 14.,
                                18., 19., 20.,
                                21., 22., 23.,
                                27., 28., 29.,
                                30., 31., 32.};
  const TestInputDef<float> input_def({1, 4, 2, 3}, false, X);
  const std::vector<ONNX_NAMESPACE::AttributeProto> shuffle_attrs =
      {test::MakeAttribute("blocksize", static_cast<int64_t>(2)),
       test::MakeAttribute("mode", "CRD")};

  // 1x1 identity Conv preserves values while giving the shuffle a quantized producer.
  auto add_identity_conv = [](ModelTestBuilder& builder, const std::string& input, const std::string& output) {
    std::vector<float> weights(16, 0.0f);
    for (int64_t i = 0; i < 4; ++i) {
      weights[i * 4 + i] = 1.0f;
    }
    builder.MakeInitializer<float>("W", {4, 4, 1, 1}, weights);
    builder.MakeInitializer<float>("B", {4}, std::vector<float>(4, 0.0f));

    std::vector<ONNX_NAMESPACE::AttributeProto> conv_attrs;
    conv_attrs.push_back(builder.MakeStringAttribute("auto_pad", "NOTSET"));
    conv_attrs.push_back(builder.MakeIntsAttribute("pads", std::vector<int64_t>{0, 0, 0, 0}));
    conv_attrs.push_back(builder.MakeIntsAttribute("strides", std::vector<int64_t>{1, 1}));
    conv_attrs.push_back(builder.MakeIntsAttribute("dilations", std::vector<int64_t>{1, 1}));
    builder.AddNode("Conv", "Conv", {input, "W", "B"}, {output}, kOnnxDomain, conv_attrs);
  };

  GetTestModelFn f32_fn = [&](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "X", input_def);
    add_identity_conv(builder, "X", "C");
    builder.AddNode("Shuffle", "DepthToSpace", {"C"}, {"Y"}, kOnnxDomain, shuffle_attrs);
    builder.MakeOutput("Y");
  };

  GetTestQDQModelFn<uint8_t> qdq_fn = [&](ModelTestBuilder& builder,
                                          std::vector<QuantParams<uint8_t>>& output_qparams) {
    MakeTestInput<float>(builder, "X", input_def);
    const QuantParams<uint8_t> qp = GetTestInputQuantParams<uint8_t>(input_def);
    const std::string x_dq = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X", qp.scale, qp.zero_point);
    add_identity_conv(builder, x_dq, "C");
    builder.AddQuantizeLinearNode<uint8_t>("shuffle_in_q", "C", qp.scale, qp.zero_point, "Cq");
    builder.AddNode("Shuffle", "DepthToSpace", {"Cq"}, {"Sq"}, kOnnxDomain, shuffle_attrs);
    builder.AddDequantizeLinearNode<uint8_t>("shuffle_out_dq", "Sq",
                                             output_qparams[0].scale, output_qparams[0].zero_point, "Y");
    builder.MakeOutput("Y");
  };

  TestQDQModelAccuracy(f32_fn, qdq_fn, provider_options, /*opset*/ 13, ExpectedEPNodeAssignment::All);
}

// Test float32 SpaceToDepth on HTP.
// TODO: Disabling it due to known issues
// Will be enabled once those issues are resolved
TEST_F(QnnHTPBackendTests, DISABLED_SpaceToDepthOp_FP32) {
  const std::vector<float> X = {0.0f, 0.1f, 0.2f, 0.3f,
                                1.0f, 1.1f, 1.2f, 1.3f,

                                2.0f, 2.1f, 2.2f, 2.3f,
                                3.0f, 3.1f, 3.2f, 3.3f};
  RunOpTest<float>("SpaceToDepth",
                   {TestInputDef<float>({1, 2, 2, 4}, false, X)},
                   {test::MakeAttribute("blocksize", static_cast<int64_t>(2))},
                   11,
                   ExpectedEPNodeAssignment::All);
}

// Test 8-bit QDQ SpaceToDepth.
TEST_F(QnnHTPBackendTests, SpaceToDepthOp) {
  const std::vector<float> X = {0.0f, 0.1f, 0.2f, 0.3f,
                                1.0f, 1.1f, 1.2f, 1.3f,

                                2.0f, 2.1f, 2.2f, 2.3f,
                                3.0f, 3.1f, 3.2f, 3.3f};
  RunQDQOpTest<uint8_t>("SpaceToDepth",
                        {TestInputDef<float>({1, 2, 2, 4}, false, X)},
                        {test::MakeAttribute("blocksize", static_cast<int64_t>(2))},
                        11,
                        ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ SpaceToDepth.
TEST_F(QnnHTPBackendTests, SpaceToDepthOp_U16) {
  const std::vector<float> X = {0.0f, 0.1f, 0.2f, 0.3f,
                                1.0f, 1.1f, 1.2f, 1.3f,

                                2.0f, 2.1f, 2.2f, 2.3f,
                                3.0f, 3.1f, 3.2f, 3.3f};
  RunQDQOpTest<uint16_t>("SpaceToDepth",
                         {TestInputDef<float>({1, 2, 2, 4}, false, X)},
                         {test::MakeAttribute("blocksize", static_cast<int64_t>(2))},
                         11,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,  // Op's domain
                         true);        // Use com.microsoft domain for Q/DQ ops
}

TEST_F(QnnHTPBackendTests, QuantAccuracyTest) {
  ProviderOptions provider_options;

  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  // Note: a graph input -> Q -> DQ -> is optimized by Qnn to have a perfectly accurate output.
  // ORT's CPU EP, on the otherhand, actually quantizes and dequantizes the input, which leads to different outputs.
  auto builder_func = [](ModelTestBuilder& builder) {
    const TestInputDef<float> input0_def({1, 2, 3}, false, {1.0f, 2.0f, 10.0f, 20.0f, 100.0f, 200.0f});

    // input -> Q -> Transpose -> DQ -> output
    MakeTestInput<float>(builder, "input0", input0_def);
    const QuantParams<uint8_t> qparams = GetTestInputQuantParams<uint8_t>(input0_def);

    builder.AddQuantizeLinearNode<uint8_t>("q_in", "input0", qparams.scale, qparams.zero_point, "quant_input");

    builder.AddNode("Transpose",
                    "Transpose",
                    {"quant_input"},
                    {"op_output"});

    builder.MakeOutput("Y");
    builder.AddDequantizeLinearNode<uint8_t>("dq_out", "op_output", qparams.scale, qparams.zero_point, "Y");
  };

  // Runs model with DQ-> Atan-> Q and compares the outputs of the CPU and QNN EPs.
  // 1st run will generate the Qnn context cache binary file
  RunQnnModelTest(builder_func,
                  provider_options,
                  13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All});
}

// Test 8-bit QDQ Add
TEST_F(QnnHTPBackendTests, BinaryOp_Add4D) {
  RunQDQOpTest<uint8_t>("Add",
                        {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ Add
TEST_F(QnnHTPBackendTests, BinaryOp_Add4D_U16) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  RunQDQOpTest<uint16_t>("Add",
                         {TestInputDef<float>({1, 2, 2, 2}, false, input_data),
                          TestInputDef<float>({1, 2, 2, 2}, false, input_data)},
                         {},
                         17,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use com.microsoft Q/DQ ops
}

// Test double Add.
TEST_F(QnnHTPBackendTests, BinaryOp_Add4D_FP64) {
  // Wrap FP64 in between since QNN cannot handle model IO in FP64 currently.
  GetTestModelFn builder = [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", TestInputDef<float>({1, 2, 2, 3}, false, -1.0, 1.0));

    builder.AddNode("cast1",
                    "Cast",
                    {"input"},
                    {"cast1_output"},
                    kOnnxDomain,
                    {builder.MakeScalarAttribute(
                        "to",
                        static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_DOUBLE))});

    MakeTestInput<double>(builder, "add_const", TestInputDef<double>({3}, true, {1.0, 0.5, -0.3}));
    builder.AddNode("add", "Add", {"cast1_output", "add_const"}, {"add_output"}, kOnnxDomain);

    builder.AddNode("cast2",
                    "Cast",
                    {"add_output"},
                    {"output"},
                    kOnnxDomain,
                    {builder.MakeScalarAttribute(
                        "to",
                        static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT))});
    builder.MakeOutput("output");
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  provider_options["enable_htp_fp16_precision"] = "1";

  RunQnnModelTest(builder,
                  provider_options,
                  17,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3)});
}

// Variadic (>2 input) Sum decomposed into a QNN binary-op chain.
// QDQ path exercises DQ -> float Add chain -> Q (so partial sums do not clamp).

TEST_F(QnnHTPBackendTests, VariadicOp_Sum_2Inputs) {
  RunQDQOpTest<uint8_t>("Sum",
                        {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// 3-input 8-bit QDQ Sum.
TEST_F(QnnHTPBackendTests, VariadicOp_Sum_3Inputs) {
  RunQDQOpTest<uint8_t>("Sum",
                        {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// 3-input 16-bit QDQ Sum (exercises the 16-bit requant path).
TEST_F(QnnHTPBackendTests, VariadicOp_Sum_3Inputs_U16) {
  RunQDQOpTest<uint16_t>("Sum",
                         {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                          TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                          TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)},
                         {},
                         17,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use com.microsoft Q/DQ ops (16-bit zero-point needs contrib domain)
}

// Test 8-bit QDQ Sub
TEST_F(QnnHTPBackendTests, BinaryOp_Sub4D) {
  RunQDQOpTest<uint8_t>("Sub",
                        {TestInputDef<float>({1, 3, 8, 8}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 3, 8, 8}, false, -10.0f, 10.0f)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ Sub
TEST_F(QnnHTPBackendTests, BinaryOp_Sub4D_U16) {
  std::vector<float> input0_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  std::vector<float> input1_data = GetFloatDataInRange(0.0f, 20.0f, 8);
  RunQDQOpTest<uint16_t>("Sub",
                         {TestInputDef<float>({1, 2, 2, 2}, false, input0_data),
                          TestInputDef<float>({1, 2, 2, 2}, false, input1_data)},
                         {},
                         17,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use com.microsoft Q/DQ ops
}

TEST_F(QnnHTPBackendTests, BinaryOp_Sub4D_LargeInputs) {
  RunQDQOpTest<uint8_t>("Sub",
                        {TestInputDef<float>({1, 3, 768, 1152}, false, -1.0f, 1.0f),
                         TestInputDef<float>({1, 3, 768, 1152}, false, -1.0f, 1.0f)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, BinaryOp_Sub4D_Broadcast) {
  RunQDQOpTest<uint8_t>("Sub",
                        {TestInputDef<float>({1, 3, 768, 1152}, false, -1.0f, 1.0f),
                         TestInputDef<float>({3, 1, 1}, true, {1.0f, 0.5f, -0.3f})},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of QDQ Pow
// TODO: This fails on Linux (HTP emulation). Works on Windows ARM64.
// Inaccuracy detected for output 'output', element 0.
// Output quant params: scale=0.051073111593723297, zero_point=2.
// Expected val: 0.0099999997764825821
// QNN QDQ val: 12.921497344970703 (err 12.911497116088867)
// CPU QDQ val: -0.10214622318744659 (err 0.11214622110128403)
TEST_F(QnnHTPBackendTests, BinaryOp_Pow) {
  QNN_SKIP_TEST_ON_LINUX("Output value mismatch");
  std::vector<float> bases_input = {-10.0f, -8.0f, -6.0f, 1.0f, 2.0f, 3.0f, 5.5f, 10.0f};
  std::vector<float> exponents_input = {-2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f, 1.5f, 0.2f};
  RunQDQOpTest<uint8_t>("Pow",
                        {TestInputDef<float>({1, 2, 2, 2}, false, bases_input),
                         TestInputDef<float>({1, 2, 2, 2}, false, exponents_input)},
                        {},
                        15,
                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of QDQ PRelu with dynamic slopes.
TEST_F(QnnHTPBackendTests, BinaryOp_PRelu_DynamicSlopes) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  std::vector<float> slopes_data = GetFloatDataInRange(-1.0f, 1.0f, 8);
  RunQDQOpTest<uint8_t>("PRelu",
                        {TestInputDef<float>({1, 2, 2, 2}, false, input_data),
                         TestInputDef<float>({1, 2, 2, 2}, false, slopes_data)},
                        {},
                        16,
                        ExpectedEPNodeAssignment::All);
}

// Test accuracy of QDQ PRelu with static slope weights.
TEST_F(QnnHTPBackendTests, BinaryOp_PRelu_StaticSlopes) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  std::vector<float> slopes_data = GetFloatDataInRange(-1.0f, 1.0f, 8);
  RunQDQOpTest<uint8_t>("PRelu",
                        {TestInputDef<float>({1, 2, 2, 2}, false, input_data),
                         TestInputDef<float>({1, 2, 2, 2}, true, slopes_data)},
                        {},
                        16,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, BinaryOp_Div4D_SmallInputs) {
  std::vector<float> input0_data = {-10.0f, -8.0f, -1.0f, 0.0f, 1.0f, 2.1f, 8.0f, 10.0f};
  std::vector<float> input1_data = {5.0f, 4.0f, 1.0f, 1.0f, 1.0f, 4.0f, 4.0f, 5.0f};
  RunQDQOpTest<uint8_t>("Div",
                        {TestInputDef<float>({1, 2, 2, 2}, false, input0_data),
                         TestInputDef<float>({1, 2, 2, 2}, false, input1_data)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ Sub with small input values.
TEST_F(QnnHTPBackendTests, BinaryOp_Div4D_U16_SmallInputs) {
  std::vector<float> input0_data = {-10.0f, -8.0f, -1.0f, 0.0f, 1.0f, 2.1f, 8.0f, 10.0f};
  std::vector<float> input1_data = {5.0f, 4.0f, 1.0f, 1.0f, 1.0f, 4.0f, 4.0f, 5.0f};
  RunQDQOpTest<uint16_t>("Div",
                         {TestInputDef<float>({1, 2, 2, 2}, false, input0_data),
                          TestInputDef<float>({1, 2, 2, 2}, false, input1_data)},
                         {},
                         17,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use com.microsoft Q/DQ ops
}

// Create non-zero second input to avoid zero divisor cases.
TEST_F(QnnHTPBackendTests, BinaryOp_Div4D_LargeInputs) {
  RunQDQOpTest<uint8_t>("Div",
                        {TestInputDef<float>({1, 3, 768, 1152}, false, -1.0f, 1.0f),
                         TestInputDef<float>({1, 3, 768, 1152}, false, 1.0f, 2.0f)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, BinaryOp_Div4D_Broadcast) {
  RunQDQOpTest<uint8_t>("Div",
                        {TestInputDef<float>({1, 3, 768, 1152}, false, -1.0f, 1.0f),
                         TestInputDef<float>({3, 1, 1}, true, {1.0f, 0.5f, -0.3f})},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// Test 8-bit QDQ Mul
TEST_F(QnnHTPBackendTests, BinaryOp_Mul4D) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0, 10.0f, 8);
  RunQDQOpTest<uint8_t>("Mul",
                        {TestInputDef<float>({1, 2, 2, 2}, false, input_data),
                         TestInputDef<float>({1, 2, 2, 2}, false, input_data)},
                        {},
                        17,
                        ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ Mul
TEST_F(QnnHTPBackendTests, BinaryOp_Mul4D_U16) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  RunQDQOpTest<uint16_t>("Mul",
                         {TestInputDef<float>({1, 2, 2, 2}, false, input_data),
                          TestInputDef<float>({1, 2, 2, 2}, false, input_data)},
                         {},
                         17,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);  // Use com.microsoft Q/DQ ops
}

// Test And
TEST_F(QnnHTPBackendTests, BinaryOp_And4D) {
  RunOpTest<bool>("And",
                  {TestInputDef<bool>({1, 4}, false, {false, false, true, true}),
                   TestInputDef<bool>({1, 4}, false, {false, true, false, true})},
                  {},
                  17,
                  ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Xor4D) {
  RunOpTestOnCPU<bool>("Xor",
                       {TestInputDef<bool>({1, 4}, false, {false, false, true, true}),
                        TestInputDef<bool>({1, 4}, false, {false, true, false, true})},
                       {},
                       17,
                       ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, Xor4D) {
  RunOpTest<bool>("Xor",
                  {TestInputDef<bool>({1, 4}, false, {false, false, true, true}),
                   TestInputDef<bool>({1, 4}, false, {false, true, false, true})},
                  {},
                  17,
                  ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, XorBroadcast) {
  std::vector<bool> a_data(2 * 1 * 4);
  std::vector<bool> b_data(2 * 3 * 4);
  for (size_t i = 0; i < a_data.size(); ++i) a_data[i] = (i % 2) == 0;
  for (size_t i = 0; i < b_data.size(); ++i) b_data[i] = (i % 3) == 0;

  RunOpTest<bool>("Xor",
                  {TestInputDef<bool>({2, 1, 4}, false, a_data),
                   TestInputDef<bool>({2, 3, 4}, false, b_data)},
                  {},
                  17,
                  ExpectedEPNodeAssignment::All);
}

// Test Reciprocal on HTP
TEST_F(QnnHTPBackendTests, Reciprocal_Basic_FLOAT) {
  RunOpTest<float>("Reciprocal",
                   {TestInputDef<float>({2, 2}, false, {1.0f, 2.0f, 0.5f, 4.0f})},
                   {},  // No attributes
                   13,
                   ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, Reciprocal_Basic_FP16) {
  RunFP16OpTest("Reciprocal",
                {TestInputDef<float>({2, 2}, false, {1.0f, 2.0f, 0.5f, 4.0f})},
                {},  // No attributes
                13,
                ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, Reciprocal_QU8) {
  RunQDQOpTest<uint8_t>("Reciprocal",
                        {TestInputDef<float>({2, 2}, false, GetFloatDataInRange(1.0f, 5.0f, 4))},
                        {},  // No attributes
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test Mean Op on HTP
TEST_F(QnnHTPBackendTests, Mean_TwoInputs) {
  std::vector<float> input1 = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> input2 = {5.0f, 6.0f, 7.0f, 8.0f};

  RunOpTest<float>("Mean",
                   {
                       TestInputDef<float>({4}, false, std::move(input1)),
                       TestInputDef<float>({4}, false, std::move(input2)),
                   },
                   {},
                   13,  // Opset version
                   ExpectedEPNodeAssignment::All);
}

// Test Mean Op with multiple inputs on HTP
TEST_F(QnnHTPBackendTests, Mean_FourInputs) {
  std::vector<float> input1 = {1.0f, 1.0f, 1.0f, 1.0f};
  std::vector<float> input2 = {2.0f, 2.0f, 2.0f, 2.0f};
  std::vector<float> input3 = {3.0f, 3.0f, 3.0f, 3.0f};
  std::vector<float> input4 = {4.0f, 4.0f, 4.0f, 4.0f};

  RunOpTest<float>("Mean",
                   {
                       TestInputDef<float>({4}, false, std::move(input1)),
                       TestInputDef<float>({4}, false, std::move(input2)),
                       TestInputDef<float>({4}, false, std::move(input3)),
                       TestInputDef<float>({4}, false, std::move(input4)),
                   },
                   {},
                   13,
                   ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, Mean_TwoInputs_QU8) {
  RunQDQOpTest<uint8_t>("Mean",
                        {TestInputDef<float>({1, 2, 2}, false, GetFloatDataInRange(0.0f, 10.0f, 4)),
                         TestInputDef<float>({1, 2, 2}, false, GetFloatDataInRange(10.0f, 20.0f, 4))},
                        {},  // No attributes for Mean
                        13,  // Opset version
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, Mean_FourInputs_QU8) {
  RunQDQOpTest<uint8_t>("Mean",
                        {TestInputDef<float>({1, 2, 2}, false, GetFloatDataInRange(0.0f, 10.0f, 4)),
                         TestInputDef<float>({1, 2, 2}, false, GetFloatDataInRange(10.0f, 20.0f, 4)),
                         TestInputDef<float>({1, 2, 2}, false, GetFloatDataInRange(20.0f, 30.0f, 4)),
                         TestInputDef<float>({1, 2, 2}, false, GetFloatDataInRange(30.0f, 40.0f, 4))},
                        {},  // No attributes for Mean
                        13,  // Opset version
                        ExpectedEPNodeAssignment::All);
}

// Test ScatterND op on HTP
TEST_F(QnnHTPBackendTests, ScatterND_int64_int64) {
  std::vector<int64_t> data = {0, 1, 2, 3};
  std::vector<int64_t> indices = {1};
  std::vector<int64_t> updates = {10};
  RunOpTest<int64_t>("ScatterND",
                     {
                         TestInputDef<int64_t>({4}, false, std::move(data)),
                         TestInputDef<int64_t>({1, 1}, false, std::move(indices)),
                         TestInputDef<int64_t>({1}, false, std::move(updates)),
                     },
                     {},
                     17,
                     ExpectedEPNodeAssignment::All);
}

// Test that Or is not yet supported on CPU backend.
TEST_F(QnnHTPBackendTests, BinaryOp_HTP_Or_Unsupported) {
  RunOpTest<bool>("Or",
                  {TestInputDef<bool>({1, 4}, false, {false, false, true, true}),
                   TestInputDef<bool>({1, 4}, false, {false, true, false, true})},
                  {},
                  17,
                  ExpectedEPNodeAssignment::All);
}

// Test ScatterND with reduction ADD on HTP
TEST_F(QnnHTPBackendTests, ScatterND_int64_int64_reduction_add) {
  std::vector<int64_t> data = {0, 1, 2, 3};
  std::vector<int64_t> indices = {1};
  std::vector<int64_t> updates = {10};
  RunOpTest<int64_t>("ScatterND",
                     {
                         TestInputDef<int64_t>({4}, false, std::move(data)),
                         TestInputDef<int64_t>({1, 1}, false, std::move(indices)),
                         TestInputDef<int64_t>({1}, false, std::move(updates)),
                     },
                     {
                         test::MakeAttribute("reduction", "add"),
                     },
                     17,
                     ExpectedEPNodeAssignment::All);
}

// Test ScatterND with reduction Mul on HTP
TEST_F(QnnHTPBackendTests, ScatterND_int64_int64_reduction_mul) {
  std::vector<int64_t> data = {0, 1, 2, 3};
  std::vector<int64_t> indices = {1};
  std::vector<int64_t> updates = {10};
  RunOpTest<int64_t>("ScatterND",
                     {
                         TestInputDef<int64_t>({4}, false, std::move(data)),
                         TestInputDef<int64_t>({1, 1}, false, std::move(indices)),
                         TestInputDef<int64_t>({1}, false, std::move(updates)),
                     },
                     {
                         test::MakeAttribute("reduction", "mul"),
                     },
                     17,
                     ExpectedEPNodeAssignment::All);
}

// Test ScatterND with reduction Max on CPU Fallback
TEST_F(QnnHTPBackendTests, ScatterND_int64_int64_reduction_max) {
  std::vector<int64_t> data = {0, 1, 2, 3};
  std::vector<int64_t> indices = {1};
  std::vector<int64_t> updates = {10};
  RunOpTest<int64_t>("ScatterND",
                     {
                         TestInputDef<int64_t>({4}, false, std::move(data)),
                         TestInputDef<int64_t>({1, 1}, false, std::move(indices)),
                         TestInputDef<int64_t>({1}, false, std::move(updates)),
                     },
                     {
                         test::MakeAttribute("reduction", "max"),
                     },
                     17,
                     ExpectedEPNodeAssignment::None);
}

// Test ScatterND with reduction Min on CPU Fallback
TEST_F(QnnHTPBackendTests, ScatterND_int64_int64_reduction_min) {
  std::vector<int64_t> data = {0, 1, 2, 3};
  std::vector<int64_t> indices = {1};
  std::vector<int64_t> updates = {10};
  RunOpTest<int64_t>("ScatterND",
                     {
                         TestInputDef<int64_t>({4}, false, std::move(data)),
                         TestInputDef<int64_t>({1, 1}, false, std::move(indices)),
                         TestInputDef<int64_t>({1}, false, std::move(updates)),
                     },
                     {
                         test::MakeAttribute("reduction", "min"),
                     },
                     17,
                     ExpectedEPNodeAssignment::None);
}

// Test ScatterElements with default attributes on CPU
TEST_F(QnnCPUBackendTests, ScatterElements_Float_Reduction_None) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  RunOpTestOnCPU<float, int64_t>("ScatterElements",
                                 {
                                     TestInputDef<float>({4}, false, std::move(data)),
                                 },
                                 {
                                     TestInputDef<int64_t>({1}, false, std::move(indices)),
                                 },
                                 {
                                     TestInputDef<float>({1}, false, std::move(updates)),
                                 },
                                 {},
                                 17,
                                 ExpectedEPNodeAssignment::All);
}

// Test ScatterElements with reduction Add on CPU
TEST_F(QnnCPUBackendTests, ScatterElements_Float_Reduction_Add) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  RunOpTestOnCPU<float, int64_t>("ScatterElements",
                                 {
                                     TestInputDef<float>({4}, false, std::move(data)),
                                 },
                                 {
                                     TestInputDef<int64_t>({1}, false, std::move(indices)),
                                 },
                                 {
                                     TestInputDef<float>({1}, false, std::move(updates)),
                                 },
                                 {
                                     test::MakeAttribute("reduction", "add"),
                                 },
                                 17,
                                 ExpectedEPNodeAssignment::All);
}

// Test ScatterElements with default attributes on HTP
TEST_F(QnnHTPBackendTests, ScatterElements_Float_Reduction_None) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif

  RunQnnModelTest(BuildOpTestCase<float, int64_t>(
                      "ScatterElements_node",
                      "ScatterElements",
                      {
                          TestInputDef<float>({4}, false, std::move(data)),
                      },
                      {
                          TestInputDef<int64_t>({1}, false, std::move(indices)),
                      },
                      {
                          TestInputDef<float>({1}, false, std::move(updates)),
                      },
                      {},
                      kOnnxDomain),
                  provider_options,
                  17,
                  EPVerificationParams{ExpectedEPNodeAssignment::All});
}

// Test ScatterElements with default attributes on HTP
// HTP implicitly expects that data and updates tensors share the same encoding,
// Therefore, we need to combine their quantization parameters.
TEST_F(QnnHTPBackendTests, ScatterElements_Int8_Reduction_None) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  RunQDQOpTest<uint8_t, int64_t>("ScatterElements",
                                 {
                                     TestInputDef<float>({4}, false, std::move(data)),
                                 },
                                 {
                                     TestInputDef<int64_t>({1}, false, std::move(indices)),
                                 },
                                 {
                                     TestInputDef<float>({1}, false, std::move(updates)),
                                 },
                                 {},
                                 17,
                                 ExpectedEPNodeAssignment::All,
                                 kOnnxDomain,
                                 false,
                                 QDQTolerance(),
                                 true);  // combine_quant_inputs_qparams
}

// Test ScatterElements with reduction ADD on HTP
// HTP implicitly expects that data and updates tensors share the same encoding,
// Therefore, we need to combine their quantization parameters.
TEST_F(QnnHTPBackendTests, ScatterElements_Int8_Reduction_Add) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  RunQDQOpTest<uint8_t, int64_t>("ScatterElements",
                                 {
                                     TestInputDef<float>({4}, false, std::move(data)),
                                 },
                                 {
                                     TestInputDef<int64_t>({1}, false, std::move(indices)),
                                 },
                                 {
                                     TestInputDef<float>({1}, false, std::move(updates)),
                                 },
                                 {
                                     test::MakeAttribute("reduction", "add"),
                                 },
                                 17,
                                 ExpectedEPNodeAssignment::All,
                                 kOnnxDomain,
                                 false,
                                 QDQTolerance(),
                                 true);  // combine_quant_inputs_qparams
}

// Test ScatterElements with reduction Max on HTP
TEST_F(QnnHTPBackendTests, ScatterElements_Int8_Reduction_Max) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  RunQDQOpTest<uint8_t, int64_t>("ScatterElements",
                                 {
                                     TestInputDef<float>({4}, false, std::move(data)),
                                 },
                                 {
                                     TestInputDef<int64_t>({1}, false, std::move(indices)),
                                 },
                                 {
                                     TestInputDef<float>({1}, false, std::move(updates)),
                                 },
                                 {
                                     test::MakeAttribute("reduction", "max"),
                                 },
                                 17,
                                 ExpectedEPNodeAssignment::All,
                                 kOnnxDomain,
                                 false,
                                 QDQTolerance(),
                                 true);  // combine_quant_inputs_qparams
}

// Test ScatterElements with reduction Mul on HTP
TEST_F(QnnHTPBackendTests, ScatterElements_int8_reduction_mul) {
  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<int64_t> indices = {1};
  std::vector<float> updates = {10.0f};
  RunQDQOpTest<uint8_t, int64_t>("ScatterElements",
                                 {
                                     TestInputDef<float>({4}, false, std::move(data)),
                                 },
                                 {
                                     TestInputDef<int64_t>({1}, false, std::move(indices)),
                                 },
                                 {
                                     TestInputDef<float>({1}, false, std::move(updates)),
                                 },
                                 {
                                     test::MakeAttribute("reduction", "mul"),
                                 },
                                 17,
                                 ExpectedEPNodeAssignment::All,
                                 kOnnxDomain,
                                 false,
                                 QDQTolerance(),
                                 true);  // combine_quant_inputs_qparams
}

// Test ScatterElements with int32 inputs on HTP
TEST_F(QnnHTPBackendTests, ScatterElements_Int32_Reduction_None) {
  std::vector<int32_t> data = {0, 1, 2, 3};
  std::vector<int32_t> indices = {1};
  std::vector<int32_t> updates = {10};
  RunOpTest<int32_t, int32_t>("ScatterElements",
                              {
                                  TestInputDef<int32_t>({4}, false, std::move(data)),
                              },
                              {
                                  TestInputDef<int32_t>({1}, false, std::move(indices)),
                              },
                              {
                                  TestInputDef<int32_t>({1}, false, std::move(updates)),
                              },
                              {},
                              17,
                              ExpectedEPNodeAssignment::All);
}

// Test QDQ Concat: 3 inputs concatenated at the last axis.
TEST_F(QnnHTPBackendTests, VariadicOp_Concat_3Inputs_LastAxis) {
  RunQDQOpTest<uint8_t>("Concat",
                        {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 2, 2, 3}, false, -1.0f, 1.0f),
                         TestInputDef<float>({1, 2, 2, 1}, false, -2.0f, 2.0f)},
                        {test::MakeAttribute("axis", static_cast<int64_t>(-1))},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// Test QDQ Concat: 2 inputs concatenated at the second axis.
TEST_F(QnnHTPBackendTests, VariadicOp_Concat_2Inputs_2ndAxis) {
  RunQDQOpTest<uint8_t>("Concat",
                        {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f),
                         TestInputDef<float>({1, 3, 2, 2}, false, -2.0f, 2.0f)},
                        {test::MakeAttribute("axis", static_cast<int64_t>(1))},
                        13,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, LpNormalization_u8_rank4) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  RunQDQOpTest<uint8_t>("LpNormalization",
                        {TestInputDef<float>({1, 2, 2, 2}, false, input_data)},
                        {test::MakeAttribute("axis", static_cast<int64_t>(-1)),  // Last axis
                         test::MakeAttribute("p", static_cast<int64_t>(2))},     // Order 2 to map to QNN's L2Norm operator
                        13,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, LpNormalization_u16_rank4) {
  std::vector<float> input_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  RunQDQOpTest<uint16_t>("LpNormalization",
                         {TestInputDef<float>({1, 2, 2, 2}, false, input_data)},
                         {test::MakeAttribute("axis", static_cast<int64_t>(-1)),  // Last axis
                          test::MakeAttribute("p", static_cast<int64_t>(2))},     // Order 2 to map to QNN's L2Norm operator
                         13,
                         ExpectedEPNodeAssignment::All,
                         kOnnxDomain,
                         true);
}

static GetTestQDQModelFn<uint16_t> BuildQDQConvertAddTestCase(const TestInputDef<float>& input0_def,
                                                              const TestInputDef<float>& input1_def) {
  return [input0_def, input1_def](ModelTestBuilder& builder, std::vector<QuantParams<uint16_t>>& output_qparams) {
    constexpr bool use_contrib_qdq = true;

    MakeTestInput<float>(builder, "input0", input0_def);
    MakeTestInput<float>(builder, "input1", input1_def);

    // Input0 -> Quantize(u8) -> Dequantize(u8 to float) -> input0_after_qdq
    const QuantParams<uint8_t> input0_u8_qparams = GetTestInputQuantParams<uint8_t>(input0_def);
    const std::string input0_after_qdq =
        AddQDQNodePair<uint8_t>(builder, "input0_u8", "input0",
                                input0_u8_qparams.scale, input0_u8_qparams.zero_point, use_contrib_qdq);

    // input0_after_qdq -> Quantize(u16) -> Dequantize(u16 to float) -> input0_after_convert
    const QuantParams<uint16_t> input0_u16_qparams = GetTestInputQuantParams<uint16_t>(input0_def);
    const std::string input0_after_convert =
        AddQDQNodePair<uint16_t>(builder, "input0_u16", input0_after_qdq,
                                 input0_u16_qparams.scale, input0_u16_qparams.zero_point, use_contrib_qdq);

    // Input1 -> Quantize(u16) -> Dequantize(u16 to float) -> input1_after_qdq
    const QuantParams<uint16_t> input1_qparams = GetTestInputQuantParams<uint16_t>(input1_def);
    const std::string input1_after_qdq =
        AddQDQNodePair<uint16_t>(builder, "input1_u16", "input1",
                                 input1_qparams.scale, input1_qparams.zero_point, use_contrib_qdq);

    // Add op -> op_output
    builder.AddNode("Add",
                    "Add",
                    {input0_after_convert, input1_after_qdq},
                    {"add_out"});

    // op_output -> Q -> DQ -> output
    output_qparams[0] = output_qparams[0];  // no-op, but explicit about use.
    AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "qdq_out", "add_out",
                                                    output_qparams[0].scale, output_qparams[0].zero_point,
                                                    use_contrib_qdq);
  };
}

// Test quantization type conversion (mixed precision) with Add.
// First input is converted from uint8_t to uint16_t.
TEST_F(QnnHTPBackendTests, Add_U8_U16_Convert) {
  std::vector<float> input0_data = GetFloatDataInRange(-10.0f, 10.0f, 8);
  std::vector<float> input1_data = GetFloatDataInRange(-20.0f, 20.0f, 8);
  TestInputDef<float> input0_def({1, 2, 2, 2}, false, input0_data);
  TestInputDef<float> input1_def({1, 2, 2, 2}, false, input1_data);

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestQDQModelAccuracy(BuildOpTestCase<float>("Add_node", "Add", {input0_def, input1_def}, {}, {}, kOnnxDomain),
                       BuildQDQConvertAddTestCase(input0_def, input1_def),
                       provider_options,
                       18,
                       ExpectedEPNodeAssignment::All);
}

// Builds a unary op model with a mismatched input/output QDQ type, exercising the precision bridge.
template <typename InputQType, typename OutputQType>
static GetTestQDQModelFn<OutputQType> BuildQDQUnaryMixedDtypeTestCase(const std::string& op_type,
                                                                      const TestInputDef<float>& input_def) {
  return [op_type, input_def](ModelTestBuilder& builder, std::vector<QuantParams<OutputQType>>& output_qparams) {
    MakeTestInput<float>(builder, "input", input_def);
    const QuantParams<InputQType> input_qparams = GetTestInputQuantParams<InputQType>(input_def);
    const std::string input_after_qdq =
        AddQDQNodePair<InputQType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    builder.AddNode(op_type, op_type, {input_after_qdq}, {"Y"}, kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "Y",
                                                       output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

// Builds a binary op model where the two inputs and/or output can use different QDQ types.
template <typename Input0QType, typename Input1QType, typename OutputQType>
static GetTestQDQModelFn<OutputQType> BuildQDQBinaryMixedDtypeTestCase(const std::string& op_type,
                                                                       const TestInputDef<float>& input0_def,
                                                                       const TestInputDef<float>& input1_def) {
  return [op_type, input0_def, input1_def](ModelTestBuilder& builder,
                                           std::vector<QuantParams<OutputQType>>& output_qparams) {
    MakeTestInput<float>(builder, "input0", input0_def);
    const QuantParams<Input0QType> input0_qparams = GetTestInputQuantParams<Input0QType>(input0_def);
    const std::string input0_after_qdq =
        AddQDQNodePair<Input0QType>(builder, "qdq_in0", "input0", input0_qparams.scale, input0_qparams.zero_point);

    MakeTestInput<float>(builder, "input1", input1_def);
    const QuantParams<Input1QType> input1_qparams = GetTestInputQuantParams<Input1QType>(input1_def);
    const std::string input1_after_qdq =
        AddQDQNodePair<Input1QType>(builder, "qdq_in1", "input1", input1_qparams.scale, input1_qparams.zero_point);

    builder.AddNode(op_type, op_type, {input0_after_qdq, input1_after_qdq}, {"Y"}, kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "Y",
                                                       output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

// Sigmoid computed at u16 (its HTP-required fixed encoding), output re-quantized to u8.
TEST_F(QnnHTPBackendTests, Sigmoid_U16In_U8Out_Mixed) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestInputDef<float> input_def({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6));

  TestQDQModelAccuracy(BuildOpTestCase<float>("Sigmoid_node", "Sigmoid", {input_def}, {}, {}, kOnnxDomain),
                       BuildQDQUnaryMixedDtypeTestCase<uint16_t, uint8_t>("Sigmoid", input_def),
                       provider_options, 21, ExpectedEPNodeAssignment::All);
}

// Mul with mismatched input precisions (u8, u16); the u8 input is Converted up to u16 first.
TEST_F(QnnHTPBackendTests, Mul_U8_U16_MixedInputs) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestInputDef<float> input0_def({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8));
  TestInputDef<float> input1_def({1, 2, 2, 2}, false, GetFloatDataInRange(-20.0f, 20.0f, 8));

  TestQDQModelAccuracy(
      BuildOpTestCase<float>("Mul_node", "Mul", {input0_def, input1_def}, {}, {}, kOnnxDomain),
      BuildQDQBinaryMixedDtypeTestCase<uint8_t, uint16_t, uint16_t>("Mul", input0_def, input1_def),
      provider_options, 21, ExpectedEPNodeAssignment::All);
}

// Mul with same-precision (u8) inputs but a declared u16 output.
TEST_F(QnnHTPBackendTests, Mul_U8U8_U16Out_Mixed) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestInputDef<float> input0_def({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8));
  TestInputDef<float> input1_def({1, 2, 2, 2}, false, GetFloatDataInRange(-5.0f, 5.0f, 8));

  TestQDQModelAccuracy(
      BuildOpTestCase<float>("Mul_node", "Mul", {input0_def, input1_def}, {}, {}, kOnnxDomain),
      BuildQDQBinaryMixedDtypeTestCase<uint8_t, uint8_t, uint16_t>("Mul", input0_def, input1_def),
      provider_options, 21, ExpectedEPNodeAssignment::All);
}

// Add with same-bitwidth but differing-signedness inputs (u8, s8). AlignBinaryInputPrecision
// leaves both inputs untouched (no width mismatch); QNN HTP op validation rejects the
// mixed-signedness pair, so Add itself falls back to another EP (only the input Quantize
// nodes remain assigned to QNN).
TEST_F(QnnHTPBackendTests, Add_U8_S8_SameWidthSignednessMixed) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestInputDef<float> input0_def({1, 2, 2, 2}, false, GetFloatDataInRange(-10.0f, 10.0f, 8));
  TestInputDef<float> input1_def({1, 2, 2, 2}, false, GetFloatDataInRange(-20.0f, 20.0f, 8));

  TestQDQModelAccuracy(
      BuildOpTestCase<float>("Add_node", "Add", {input0_def, input1_def}, {}, {}, kOnnxDomain),
      BuildQDQBinaryMixedDtypeTestCase<uint8_t, int8_t, uint8_t>("Add", input0_def, input1_def),
      provider_options, 21, ExpectedEPNodeAssignment::Some);
}

TEST_F(QnnHTPBackendTests, UnaryOp_HardSigmoid_QU8) {
  RunQDQOpTest<uint8_t>("HardSigmoid",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                        {test::MakeAttribute("alpha", 0.1f),
                         test::MakeAttribute("beta", 0.4f)},
                        21,
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_HardSigmoid_QU16) {
  RunQDQOpTest<uint16_t>("HardSigmoid",
                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6))},
                         {},
                         21,
                         ExpectedEPNodeAssignment::All);
}

// Test that QDQ uint16 HardSigmoid -> Mul produces correct output
// Reproduces MobileNetV3 SE block accuracy bug where HardSigmoid output scale must be
// overridden to 1/65536 for HTP to compute Mul correctly
TEST_F(QnnHTPBackendTests, HardSigmoidMul_QU16_ScaleOverride) {
  // Build: input -> HardSigmoid -> Mul(input, hardsigmoid_output) -> output
  // This mimics SE attention: x * sigmoid(fc(x))
  auto input_def = TestInputDef<float>({1, 16, 1, 1}, false, GetFloatDataInRange(-3.0f, 3.0f, 16));

  auto build_f32_model = [input_def](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", input_def);
    builder.AddNode("HardSigmoid", "HardSigmoid", {"input"}, {"hsig_out"});
    builder.AddNode("Mul", "Mul", {"input", "hsig_out"}, {"output"});
    builder.MakeOutput("output");
  };

  auto build_qdq_model = [input_def](ModelTestBuilder& builder,
                                     std::vector<QuantParams<uint16_t>>& output_qparams) {
    MakeTestInput<float>(builder, "input", input_def);
    QuantParams<uint16_t> input_qparams = GetTestInputQuantParams<uint16_t>(input_def);

    std::string input_dq = AddQDQNodePair<uint16_t>(builder, "input_qdq", "input",
                                                    input_qparams.scale, input_qparams.zero_point, true);
    builder.AddNode("HardSigmoid", "HardSigmoid", {input_dq}, {"hsig_out"});
    std::string hsig_dq = AddQDQNodePair<uint16_t>(builder, "hsig_qdq", "hsig_out",
                                                   1.0f / 65536.0f, static_cast<uint16_t>(0), true);
    builder.AddNode("Mul", "Mul", {input_dq, hsig_dq}, {"mul_out"});
    AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "output_qdq", "mul_out",
                                                    output_qparams[0].scale, output_qparams[0].zero_point, true);
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  GetTestQDQModelFn<uint16_t> qdq_fn = build_qdq_model;
  TestQDQModelAccuracy(build_f32_model, qdq_fn, provider_options, 21,
                       ExpectedEPNodeAssignment::All, QDQTolerance());
}

// Test that QDQ HardSigmoid is supported by QNN EP.
TEST_F(QnnHTPBackendTests, UnaryOp_HardSigmoid_QDQ_Supported) {
  RunQDQOpTest<uint8_t>("HardSigmoid",
                        {TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f)},
                        {},
                        19,
                        ExpectedEPNodeAssignment::All);
}

// Check that QNN EP can support float32 HardSigmoid on HTP.
// Enables running f32 ops using fp16 precision.
TEST_F(QnnHTPBackendTests, UnaryOp_HardSigmoid_FP32_as_FP16) {
  std::vector<float> input_data = GetFloatDataInRange(-5.0f, 5.0f, 16);

  RunOpTest<float>("HardSigmoid",
                   {TestInputDef<float>({1, 2, 8}, false, input_data)},
                   {},
                   21,
                   ExpectedEPNodeAssignment::All,
                   kOnnxDomain,
                   0.004f,  // Tolerance. Comparing fp16 (QNN) with fp32 (CPU EP), so expect to need larger tolerance.
                   true);   // enable_htp_fp16_precision

  // Rank 4, non-default alpha and beta
  RunOpTest<float>("HardSigmoid",
                   {TestInputDef<float>({1, 2, 2, 4}, false, input_data)},
                   {test::MakeAttribute("alpha", 0.1f),
                    test::MakeAttribute("beta", 0.4f)},
                   21,
                   ExpectedEPNodeAssignment::All,
                   kOnnxDomain,
                   0.004f,  // Tolerance. Comparing fp16 (QNN) with fp32 (CPU EP), so expect to need larger tolerance.
                   true);   // enable_htp_fp16_precision
}

// Check that QNN EP can support float16 HardSigmoid on HTP
TEST_F(QnnHTPBackendTests, UnaryOp_HardSigmoid_FP16) {
  std::vector<float> input_data = GetFloatDataInRange(-5.0f, 5.0f, 16);

  RunFP16OpTest("HardSigmoid",
                {TestInputDef<float>({1, 2, 8}, false, input_data)},
                {},
                21,
                ExpectedEPNodeAssignment::All,
                kOnnxDomain);

  // Rank 4, non-default alpha and beta
  RunFP16OpTest("HardSigmoid",
                {TestInputDef<float>({1, 2, 2, 4}, false, input_data)},
                {test::MakeAttribute("alpha", 0.1f),
                 test::MakeAttribute("beta", 0.4f)},
                21,
                ExpectedEPNodeAssignment::All,
                kOnnxDomain);
}

// Test RandomUniformLike + Add operation on HTP backend
TEST_F(QnnHTPBackendTests, RandomUniformLikeAddTest) {
  // Create a function that builds the test model: input -> RandomUniformLike -> Add -> output
  auto build_test_case = [](ModelTestBuilder& builder) {
    // Create input tensor with shape [1, 4, 3] and float32 data
    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
                                     7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    builder.MakeInput<float>("input", {1, 4, 3}, input_data);

    // RandomUniformLike node
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
    attrs.reserve(3);
    attrs.push_back(MakeAttribute("low", 0.0f));
    attrs.push_back(MakeAttribute("high", 10.0f));
    attrs.push_back(MakeAttribute("seed", 42.0f));

    builder.AddNode("RandomUniformLike",
                    "RandomUniformLike",
                    {"input"},
                    {"random_out"},
                    kOnnxDomain,
                    attrs);

    // Add node: input + random_output
    builder.MakeOutput("Y");
    builder.AddNode("Add",
                    "Add",
                    {"input", "random_out"},
                    {"Y"});
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  // Run the test - we expect both RandomUniformLike and Add to be assigned to QNN EP
  // Do not verify outputs since RandomUniformLike randomness algo differs from ORT CPU
  RunQnnModelTest(build_test_case,
                  provider_options,
                  14,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)},
                  OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                  false);
}

// ---------------------------------------------------------------------------------------------------------------
// Acos tests (AISW-216583).
//
// Acos has no native QNN op. The EP lowers it three ways:
//   - FP32/FP16: 2 * Atan(Sqrt((1 - x) / (1 + x)))
//   - 8-bit per-tensor QDQ: Cast + Gather over a 256-entry static lookup table
//   - 16-bit per-tensor QDQ: pi/2 - Asin(x)
// Everything else (per-channel, dynamic encodings, rank > 4) must stay on CPU.
//
// QDQ and FP16 accuracy helpers (TestQDQModelAccuracy / TestFp16ModelAccuracy) skip Linux ARM64 v68 on their own.
// Tests below that bypass those helpers call CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64 explicitly.
// ---------------------------------------------------------------------------------------------------------------

// Enables FP16 precision for float graphs on HTP. On Linux x86_64 (offline compile) the EP requires soc_model together
// with enable_htp_fp16_precision.
static void EnableHtpFp16Precision(ProviderOptions& provider_options) {
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  provider_options["enable_htp_fp16_precision"] = "1";
}

// Float tolerances. The float path is a 6-op chain evaluated in HTP, so it is looser than the 1e-5 default.
// The ElementwiseAbsoluteVerifier only supports an absolute bound, so RunAcosFp32OpTest uses a fixed absolute bound;
// the custom comparison below applies atol + rtol * |expected|.
// Measured on HTP (v68 and v73): the six-op chain runs at FP16-class precision. Max abs error is 4.9e-3 at x = -1
// (Atan(inf) is evaluated as ~1.5684) and 5.8e-3 over a 4096-point sweep, i.e. about 0.18% of the pi output range.
// Bounds sit just above that and below the 0.4% QDQ accuracy rule: abs 1e-2, or atol + rtol * |expected| per element.
constexpr float kAcosFp32AbsTol = 1e-2f;
constexpr float kAcosFp32Atol = 4e-3f;
constexpr float kAcosFp32Rtol = 2e-3f;

// Within ~2.4e-4 of +/-1 the FP16 input rounds to +/-1, so the error is up to acos(1 - 2.4e-4) = 0.022 plus the chain error.
constexpr float kAcosFp32NearEndpointAtol = 3e-2f;

// Float Acos on HTP vs CPU EP. The float chain needs enable_htp_fp16_precision (v68 has no FP32). RunOpTest skips Windows
// v68 in that case; Linux ARM64 v68 is skipped here.
static void RunAcosFp32OpTest(const std::vector<TestInputDef<float>>& input_defs,
                              int opset_version,
                              ExpectedEPNodeAssignment expected_ep_assignment) {
  ProviderOptions provider_options;
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  RunOpTest("Acos", input_defs, {}, opset_version, expected_ep_assignment, kOnnxDomain, kAcosFp32AbsTol,
            /*enable_htp_fp16_precision=*/true);
}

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

  // v68 has no FP32 and needs enable_htp_fp16_precision, which v68 does not support; skip as RunAcosFp32OpTest does.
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
// CPU EP's Q (NaN to an 8-bit integer), so the QDQ accuracy harness cannot compare them. Out-of-domain LUT entries are
// therefore not covered by these tests.
template <typename QType>
static TestInputDef<float> MakeAcosAllCodesInput(float rmin, float rmax) {
  static_assert(sizeof(QType) == 1, "8-bit codes only");
  constexpr int kMinCode = static_cast<int>(std::numeric_limits<QType>::min());
  const QuantParams<QType> qparams = QuantParams<QType>::Compute(rmin, rmax);
  std::vector<float> data(256);
  for (size_t i = 0; i < data.size(); ++i) {
    int code = kMinCode + static_cast<int>(i);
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
  for (int code = kMinCode; code < kMinCode + 256; ++code) {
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
  RunAcosFp32OpTest({TestInputDef<float>({4, 6}, false, GetFloatDataInRange(-1.0f, 1.0f, 24))},
                    13,
                    ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Rank3) {
  RunAcosFp32OpTest({TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-1.0f, 1.0f, 6))},
                    13,
                    ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Rank4) {
  RunAcosFp32OpTest({TestInputDef<float>({1, 3, 4, 4}, false, GetFloatDataInRange(-1.0f, 1.0f, 48))},
                    13,
                    ExpectedEPNodeAssignment::All);
}

// T1: opset 22 is the latest Acos version (adds bfloat16); checks float still lowers at that opset.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_FP32_Opset22) {
  RunAcosFp32OpTest({TestInputDef<float>({1, 2, 3, 4}, false, GetFloatDataInRange(-1.0f, 1.0f, 24))},
                    22,
                    ExpectedEPNodeAssignment::All);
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
                          {MakeAcosAllCodesInput<uint8_t>(rmin, rmax)},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
  }
}

// T3: 8-bit QDQ Acos where the quantization range extends past |x| = 1, so some codes dequantize outside the domain.
// The data uses in-domain codes only (see MakeAcosAllCodesInput); this checks the LUT indexing and the endpoints for
// encodings wider than the domain. Out-of-domain entries (mapped to the output zero-point, since ONNX leaves Q(NaN)
// undefined) are verified on the host by QnnUnit_Acos_ComponentTest.Lut_*.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_U8_WideEncoding_InDomainCodes) {
  const std::vector<std::pair<float, float>> ranges = {{-2.0f, 2.0f}, {-1.5f, 0.5f}, {-0.5f, 1.5f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<uint8_t>("Acos",
                          {MakeAcosAllCodesInput<uint8_t>(rmin, rmax)},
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

// T3: signed 8-bit QDQ Acos. Checks that every one of the 256 codes (-128..127) lands on the right table entry,
// for the same range families as the uint8 tests.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_S8_AllCodes_InDomain) {
  const std::vector<std::pair<float, float>> ranges = {{-1.0f, 1.0f}, {-0.5f, 1.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<int8_t>("Acos",
                         {MakeAcosAllCodesInput<int8_t>(rmin, rmax)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All);
  }
}

// T3: signed 8-bit QDQ Acos with encodings wider than the domain (in-domain codes only; out-of-domain table entries are
// covered on the host by QnnUnit_Acos_ComponentTest.Lut_*).
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_S8_WideEncoding_InDomainCodes) {
  const std::vector<std::pair<float, float>> ranges = {{-2.0f, 2.0f}, {-1.5f, 0.5f}, {-0.5f, 1.5f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<int8_t>("Acos",
                         {MakeAcosAllCodesInput<int8_t>(rmin, rmax)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All);
  }
}

// T3: signed 8-bit QDQ Acos on a small rank-3 input.
TEST_F(QnnHTPBackendTests, UnaryOp_Acos_S8_Rank3) {
  RunQDQOpTest<int8_t>("Acos",
                       {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-0.5f, 0.5f, 6))},
                       {},
                       13,
                       ExpectedEPNodeAssignment::All);
}

// T4: 16-bit QDQ Acos (pi/2 - Asin lowering), modeled on UnaryOp_Atan_U16 (contrib Q/DQ ops).
// Gated by the default QDQ accuracy rule (0.4% of the output range).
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

  // Inputs 1-2e-4 .. 1-1e-4 round to +/-1 in FP16 (spacing below 1 is 2^-11, ~4.9e-4), a gap the sweep and the samples
  // above do not hit. Asserted against the wider near-endpoint bound; the measured error is recorded.
  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  RunAcosFloatAgainstCpu({-0.9999f, -0.9998f, 0.9998f, 0.9999f},
                         {1, 4},
                         kAcosFp32NearEndpointAtol,
                         0.0f,
                         &max_abs_err,
                         &max_rel_err);
  RecordProperty("acos_fp32_near_endpoint_max_abs_err", std::to_string(max_abs_err));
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
  RunAcosFp32OpTest({TestInputDef<float>({1, 2, 3, 4, 5}, false, GetFloatDataInRange(-1.0f, 1.0f, 120))},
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

  // Float HTP graph: needs enable_htp_fp16_precision and is skipped on v68 (see RunAcosFp32OpTest).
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

  const TestInputDef<float> input_def = MakeAcosAllCodesInput<uint8_t>(-1.0f, 1.0f);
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

// ---------------------------------------------------------------------------------------------------------------
// Cosh tests.
//
// Cosh has no native QNN op. The EP lowers it two ways:
//   - FP32/FP16: exp(|x| - ln2) * (1 + exp(-2|x|)), which overflows only where cosh itself does (|x| > ~11.78)
//   - 8-bit per-tensor QDQ: Cast + Gather over a 256-entry static lookup table
// Everything else (16-bit QDQ, per-channel, dynamic encodings, rank > 4) must stay on CPU.
//
// QDQ and FP16 accuracy helpers (TestQDQModelAccuracy / TestFp16ModelAccuracy) skip Linux ARM64 v68 on their own.
// Tests below that bypass those helpers call CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64 explicitly.
// ---------------------------------------------------------------------------------------------------------------

// Float tolerances. The float path runs at FP16-class precision: the input and the exp argument are each rounded to
// FP16, which costs up to ~0.2% relative error each near |x| = 4 and ~0.6% near |x| = 11. Hence a relative bound.
// RunOpTest only supports an absolute bound (sized for inputs in [-4, 4], where cosh <= 27.3);
// RunCoshFloatAgainstCpu applies atol + rtol * |expected|.
constexpr float kCoshFp32AbsTol = 0.6f;
constexpr float kCoshFp32Atol = 1e-2f;
constexpr float kCoshFp32Rtol = 2e-2f;

constexpr float kCoshChainAbsTol = 2e-2f;

// Float Cosh on HTP vs CPU EP. The float chain needs enable_htp_fp16_precision (v68 has no FP32). RunOpTest skips
// Windows v68 in that case; Linux ARM64 v68 is skipped here.
static void RunCoshFp32OpTest(const std::vector<TestInputDef<float>>& input_defs,
                              int opset_version,
                              ExpectedEPNodeAssignment expected_ep_assignment) {
  ProviderOptions provider_options;
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  RunOpTest("Cosh", input_defs, {}, opset_version, expected_ep_assignment, kOnnxDomain, kCoshFp32AbsTol,
            /*enable_htp_fp16_precision=*/true);
}

// Runs a float Cosh model on HTP and on CPU EP, then compares element by element. Elements where CPU EP returns NaN
// (NaN input) are logged and skipped. With assert_accuracy = false the
// comparison is only logged (used for inputs beyond the FP16 range of cosh).
static void RunCoshFloatAgainstCpu(const std::vector<float>& input_data,
                                   const std::vector<int64_t>& shape,
                                   float atol,
                                   float rtol,
                                   float* out_max_abs_err = nullptr,
                                   float* out_max_rel_err = nullptr,
                                   bool assert_accuracy = true) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  // v68 has no FP32 and does not support enable_htp_fp16_precision; skip as RunCoshFp32OpTest does.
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
        builder.AddNode("Cosh_node", "Cosh", {"X"}, {"Y"});
      },
      13);

  std::vector<Ort::Value> cpu_outputs;
  InferenceModelCPU(model->model_data, "cosh_cpu_ref", model->builder.feeds_, cpu_outputs);
  ASSERT_EQ(cpu_outputs.size(), 1u);

  std::vector<Ort::Value> qnn_outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "cosh_qnn", provider_options,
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
      std::cout << "[  COSH   ] NaN-input cosh(" << input_data[i] << ") at index " << i << ": CPU EP NaN, QNN "
                << actual[i] << " (not asserted)" << std::endl;
      continue;
    }

    if (!assert_accuracy) {
      std::cout << "[  COSH   ] cosh(" << input_data[i] << ") at index " << i << ": expected " << expected[i]
                << ", QNN " << actual[i] << " (not asserted)" << std::endl;
      continue;
    }

    if (!std::isfinite(actual[i])) {
      ADD_FAILURE() << "Non-finite QNN output " << actual[i] << " for cosh(" << input_data[i] << ") at index " << i
                    << ", expected " << expected[i];
      continue;
    }

    const float abs_err = std::abs(expected[i] - actual[i]);
    max_abs_err = std::max(max_abs_err, abs_err);
    if (std::abs(expected[i]) > 1e-3f) {
      max_rel_err = std::max(max_rel_err, abs_err / std::abs(expected[i]));
    }
    EXPECT_LE(abs_err, atol + rtol * std::abs(expected[i]))
        << "cosh(" << input_data[i] << ") at index " << i << ": expected " << expected[i] << ", got " << actual[i];
  }

  std::cout << "[  COSH   ] max abs error = " << max_abs_err << ", max rel error = " << max_rel_err
            << " over " << num_elems << " elements" << std::endl;

  if (out_max_abs_err != nullptr) {
    *out_max_abs_err = max_abs_err;
  }
  if (out_max_rel_err != nullptr) {
    *out_max_rel_err = max_rel_err;
  }
}

// Builds an input def that sweeps the 256 8-bit codes for a [rmin, rmax] quantization range.
// Each element is scale * (code - zero_point) for an exact grid code. Cosh is defined on all reals, so every code is
// in domain.
template <typename QType>
static TestInputDef<float> MakeCoshAllCodesInput(float rmin, float rmax) {
  static_assert(sizeof(QType) == 1, "8-bit codes only");
  constexpr int kMinCode = static_cast<int>(std::numeric_limits<QType>::min());
  const QuantParams<QType> qparams = QuantParams<QType>::Compute(rmin, rmax);

  std::vector<float> data(256);
  for (size_t i = 0; i < data.size(); ++i) {
    const int code = kMinCode + static_cast<int>(i);
    data[i] = qparams.scale * (static_cast<float>(code) - static_cast<float>(qparams.zero_point));
  }

  const std::set<float> distinct_values(data.begin(), data.end());
  EXPECT_EQ(distinct_values.size(), data.size())
      << "range [" << rmin << ", " << rmax << "]: sweep must cover every code exactly once";

  TestInputDef<float> input_def({1, 16, 16}, false, std::move(data));
  // Force the test's quantization parameters to match the (rmin, rmax) used above.
  input_def.OverrideValueRange(rmin, rmax);
  return input_def;
}

// T1: float Cosh on HTP, rank 2, 3, and 4. Inputs lie in [-4, 4], where cosh <= 27.3.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_Rank2) {
  RunCoshFp32OpTest({TestInputDef<float>({4, 6}, false, GetFloatDataInRange(-4.0f, 4.0f, 24))},
                    13,
                    ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_Rank3) {
  RunCoshFp32OpTest({TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-4.0f, 4.0f, 6))},
                    13,
                    ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_Rank4) {
  RunCoshFp32OpTest({TestInputDef<float>({1, 3, 4, 4}, false, GetFloatDataInRange(-4.0f, 4.0f, 48))},
                    13,
                    ExpectedEPNodeAssignment::All);
}

// T1: opset 22 is the latest Cosh version (adds bfloat16); checks float still lowers at that opset.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_Opset22) {
  RunCoshFp32OpTest({TestInputDef<float>({1, 2, 3, 4}, false, GetFloatDataInRange(-4.0f, 4.0f, 24))},
                    22,
                    ExpectedEPNodeAssignment::All);
}

// T2: FP16 Cosh on HTP via TestFp16ModelAccuracy (skips Linux ARM64 v68).
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP16) {
  RunFP16OpTest("Cosh",
                {TestInputDef<float>({1, 2, 2, 4}, false, GetFloatDataInRange(-3.0f, 3.0f, 16))},
                {},
                13,
                ExpectedEPNodeAssignment::All);
}

// T3: 8-bit QDQ Cosh (LUT lowering). Every one of the 256 input codes, for several (scale, zero_point) pairs.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_AllCodes) {
  const std::vector<std::pair<float, float>> ranges = {{-3.0f, 3.0f}, {-6.0f, 6.0f}, {-8.0f, 8.0f}, {-0.5f, 0.5f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<uint8_t>("Cosh",
                          {MakeCoshAllCodesInput<uint8_t>(rmin, rmax)},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
  }
}

// T3: 8-bit QDQ Cosh with asymmetric and one-sided encodings (non-trivial zero-points).
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_AsymmetricEncoding) {
  const std::vector<std::pair<float, float>> ranges = {{-2.0f, 5.0f}, {0.5f, 5.0f}, {-1.0f, 8.0f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<uint8_t>("Cosh",
                          {MakeCoshAllCodesInput<uint8_t>(rmin, rmax)},
                          {},
                          13,
                          ExpectedEPNodeAssignment::All);
  }
}

// T3: 8-bit QDQ Cosh on a small rank-3 input.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_Rank3) {
  RunQDQOpTest<uint8_t>("Cosh",
                        {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-6.0f, 6.0f, 6))},
                        {},
                        13,
                        ExpectedEPNodeAssignment::All);
}

// T3: signed 8-bit QDQ Cosh. Checks that every one of the 256 codes (-128..127) lands on the right table entry.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_S8_AllCodes) {
  const std::vector<std::pair<float, float>> ranges = {{-3.0f, 3.0f}, {-6.0f, 6.0f}, {-8.0f, 8.0f}, {-0.5f, 0.5f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<int8_t>("Cosh",
                         {MakeCoshAllCodesInput<int8_t>(rmin, rmax)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All);
  }
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_S8_AsymmetricEncoding) {
  const std::vector<std::pair<float, float>> ranges = {{-2.0f, 5.0f}, {0.5f, 5.0f}, {-1.0f, 8.0f}};
  for (const auto& [rmin, rmax] : ranges) {
    SCOPED_TRACE(testing::Message() << "input range [" << rmin << ", " << rmax << "]");
    RunQDQOpTest<int8_t>("Cosh",
                         {MakeCoshAllCodesInput<int8_t>(rmin, rmax)},
                         {},
                         13,
                         ExpectedEPNodeAssignment::All);
  }
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_S8_Rank3) {
  RunQDQOpTest<int8_t>("Cosh",
                       {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-6.0f, 6.0f, 6))},
                       {},
                       13,
                       ExpectedEPNodeAssignment::All);
}

// T8: 16-bit QDQ has no Cosh lowering; the unit stays on CPU EP and the output is still correct.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U16_FallsBackToCpu) {
  RunQDQOpTest<uint16_t>("Cosh",
                         {TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(-6.0f, 6.0f, 6))},
                         {},
                         13,
                         ExpectedEPNodeAssignment::None,
                         kOnnxDomain,
                         true);  // Q/DQ op domain is com.microsoft
}

// T5: float edge values: zero, small |x|, both signs, and values up to 11.7. cosh(11.7) ~ 6.0e4 is near the FP16 maximum.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_EdgeValues) {
  RunCoshFloatAgainstCpu({0.0f, 1.0e-3f, -1.0e-3f, 0.1f, 0.5f, -0.5f, 1.0f, -1.0f, 2.0f, 5.0f, -5.0f, 8.0f, 10.0f,
                          -10.0f, 11.0f, -11.0f, 11.5f, -11.5f, 11.7f, -11.7f},
                         {1, 20},
                         kCoshFp32Atol,
                         kCoshFp32Rtol);
}

// T5: NaN input. The CPU EP returns NaN; the HTP result is only logged. The test checks that it runs end to end; the
// finite elements are asserted.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_NaN_Logged) {
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  RunCoshFloatAgainstCpu({kNaN, 2.0f, -2.0f, 0.25f},
                         {1, 4},
                         kCoshFp32Atol,
                         kCoshFp32Rtol);
}

// T5: |x| between 11.09 and 11.78. exp(x) alone overflows FP16 from 11.09, yet cosh(x) is finite until 11.78; the
// shifted exp(|x| - ln2) form must stay finite and accurate across that window.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_FP16OverflowWindow) {
  RunCoshFloatAgainstCpu({10.9f, 11.0f, 11.09f, 11.1f, 11.3f, 11.5f, 11.7f, -11.1f, -11.3f, -11.7f},
                         {1, 10},
                         kCoshFp32Atol,
                         kCoshFp32Rtol);
}

// T5: |x| beyond the FP16 range of cosh (> ~11.78). The true result exceeds 65504, so HTP output is unspecified; the
// results are only logged.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_BeyondFp16Range_Logged) {
  RunCoshFloatAgainstCpu({12.0f, 15.0f, -20.0f, 100.0f, 6.0e4f, -6.5e4f},
                         {1, 6},
                         kCoshFp32Atol,
                         kCoshFp32Rtol,
                         nullptr,
                         nullptr,
                         /*assert_accuracy=*/false);
}

// T5: dense sweep of [-11.7, 11.7] (4096 points). Reports max abs/rel error.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_FullRangeSweep) {
  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  RunCoshFloatAgainstCpu(GetFloatDataInRange(-11.7f, 11.7f, 4096),
                         {1, 4, 32, 32},
                         kCoshFp32Atol,
                         kCoshFp32Rtol,
                         &max_abs_err,
                         &max_rel_err);
  RecordProperty("cosh_fp32_sweep_max_abs_err", std::to_string(max_abs_err));
  RecordProperty("cosh_fp32_sweep_max_rel_err", std::to_string(max_rel_err));
}

// T5: dense sweep of [-1, 1], where cosh is close to 1 and the relative error is dominated by FP16 rounding of the
// constants (ln2 and 1).
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_NearZeroSweep) {
  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  RunCoshFloatAgainstCpu(GetFloatDataInRange(-1.0f, 1.0f, 2048),
                         {1, 2, 32, 32},
                         kCoshFp32Atol,
                         kCoshFp32Rtol,
                         &max_abs_err,
                         &max_rel_err);
  RecordProperty("cosh_fp32_near_zero_max_abs_err", std::to_string(max_abs_err));
  RecordProperty("cosh_fp32_near_zero_max_rel_err", std::to_string(max_rel_err));
}

// T2: FP16 Cosh with larger inputs. Small values keep the output range wide enough for the fractional tolerance.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP16_LargeInputs) {
  RunFP16OpTest("Cosh",
                {TestInputDef<float>({1, 8}, false, {0.5f, -1.0f, 3.0f, -5.0f, 8.0f, 11.0f, -11.5f, 11.7f})},
                {},
                13,
                ExpectedEPNodeAssignment::All);
}

// T8: rank 5 float input is rejected (the shared unary lowerings support rank <= 4). Cosh stays on CPU EP.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_Rank5_FallsBackToCpu) {
  RunCoshFp32OpTest({TestInputDef<float>({1, 2, 3, 4, 5}, false, GetFloatDataInRange(-4.0f, 4.0f, 120))},
                    13,
                    ExpectedEPNodeAssignment::None);
}

// Which encoding of the QDQ unit around Cosh the negative tests below make non-constant.
enum class CoshDynamicEncoding {
  InputScale,
  InputZeroPoint,
  OutputScale,
  OutputZeroPoint,
};

// DQ -> Cosh -> Q where one of the unit's encodings is a graph input instead of an initializer.
static GetTestModelFn BuildCoshDynamicEncodingModel(CoshDynamicEncoding dynamic) {
  return [dynamic](ModelTestBuilder& builder) {
    constexpr float kInScale = 10.0f / 255.0f;
    constexpr uint8_t kInZp = 0;
    constexpr float kOutScale = 3.0f / 255.0f;
    constexpr uint8_t kOutZp = 0;

    builder.MakeInput<float>("X", {1, 2, 3}, GetFloatDataInRange(1.0f, 10.0f, 6));
    builder.AddQuantizeLinearNode<uint8_t>("q_in", "X", kInScale, kInZp, "q_in_out");

    std::string dq_scale = "dq_in_scale";
    std::string dq_zp = "dq_in_zp";
    if (dynamic == CoshDynamicEncoding::InputScale) {
      builder.MakeInput<float>(dq_scale, std::vector<int64_t>{}, std::vector<float>{kInScale});
    } else {
      builder.MakeScalarInitializer<float>(dq_scale, kInScale);
    }
    if (dynamic == CoshDynamicEncoding::InputZeroPoint) {
      builder.MakeInput<uint8_t>(dq_zp, std::vector<int64_t>{}, std::vector<uint8_t>{kInZp});
    } else {
      builder.MakeScalarInitializer<uint8_t>(dq_zp, kInZp);
    }
    builder.AddNode("dq_in", "DequantizeLinear", {"q_in_out", dq_scale, dq_zp}, {"dq_in_out"});

    builder.AddNode("Cosh_node", "Cosh", {"dq_in_out"}, {"cosh_out"});

    std::string q_scale = "q_out_scale";
    std::string q_zp = "q_out_zp";
    if (dynamic == CoshDynamicEncoding::OutputScale) {
      builder.MakeInput<float>(q_scale, std::vector<int64_t>{}, std::vector<float>{kOutScale});
    } else {
      builder.MakeScalarInitializer<float>(q_scale, kOutScale);
    }
    if (dynamic == CoshDynamicEncoding::OutputZeroPoint) {
      builder.MakeInput<uint8_t>(q_zp, std::vector<int64_t>{}, std::vector<uint8_t>{kOutZp});
    } else {
      builder.MakeScalarInitializer<uint8_t>(q_zp, kOutZp);
    }
    builder.AddNode("q_out", "QuantizeLinear", {"cosh_out", q_scale, q_zp}, {"q_out_out"});

    builder.AddDequantizeLinearNode<uint8_t>("dq_out", "q_out_out", kOutScale, kOutZp, "Y");
    builder.MakeOutput("Y");
  };
}

static void RunCoshDynamicEncodingNegativeTest(CoshDynamicEncoding dynamic) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);

  // The CPU EP runs the whole model, so the output matches the CPU reference exactly.
  RunQnnModelTest(BuildCoshDynamicEncodingModel(dynamic),
                  provider_options,
                  13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-5f)});
}

// T8: dynamic (non-initializer) encodings on the input DQ or output Q are rejected; the unit stays on CPU EP.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_DynamicInputScale_FallsBackToCpu) {
  RunCoshDynamicEncodingNegativeTest(CoshDynamicEncoding::InputScale);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_DynamicInputZeroPoint_FallsBackToCpu) {
  RunCoshDynamicEncodingNegativeTest(CoshDynamicEncoding::InputZeroPoint);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_DynamicOutputScale_FallsBackToCpu) {
  RunCoshDynamicEncodingNegativeTest(CoshDynamicEncoding::OutputScale);
}

TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_DynamicOutputZeroPoint_FallsBackToCpu) {
  RunCoshDynamicEncodingNegativeTest(CoshDynamicEncoding::OutputZeroPoint);
}

// T8: per-channel quantization on the input and output (axis 1) is rejected; the unit stays on CPU EP.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_PerChannel_FallsBackToCpu) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);

  auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", {1, 3, 2, 2}, GetFloatDataInRange(1.0f, 10.0f, 12));

    const std::vector<ONNX_NAMESPACE::AttributeProto> axis_attrs = {
        builder.MakeScalarAttribute("axis", static_cast<int64_t>(1))};

    const std::string dq_in = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X",
                                                      std::vector<float>{0.039f, 0.040f, 0.038f},
                                                      std::vector<uint8_t>{0, 0, 0},
                                                      axis_attrs, axis_attrs);

    builder.AddNode("Cosh_node", "Cosh", {dq_in}, {"cosh_out"});

    const std::string dq_out = AddQDQNodePair<uint8_t>(builder, "qdq_out", "cosh_out",
                                                       std::vector<float>{0.0118f, 0.0120f, 0.0122f},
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
static void CheckSingleQnnSubgraphForCosh(const Ort::Session& session) {
  size_t num_qnn_subgraphs = 0;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    if (subgraph.GetEpName() == kQnnExecutionProvider) {
      ++num_qnn_subgraphs;
    }
  }
  EXPECT_EQ(num_qnn_subgraphs, 1u) << "Cosh should not split the QNN partition.";
}

// T11: Exp -> Cosh -> Cos. Cosh sits between two supported ops, so the whole graph is a single QNN partition
// instead of being split by a CPU fallback. The input range keeps cosh below 3; a larger cosh would make Cos amplify
// FP16 rounding.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_FP32_ExpCoshCos_SinglePartition) {
  auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", {1, 2, 3, 4}, GetFloatDataInRange(-0.5f, 0.5f, 24));
    builder.AddNode("Exp_node", "Exp", {"X"}, {"exp_out"});
    builder.AddNode("Cosh_node", "Cosh", {"exp_out"}, {"cosh_out"});
    builder.MakeOutput("Y");
    builder.AddNode("Cos_node", "Cos", {"cosh_out"}, {"Y"});
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  // Float HTP graph: needs enable_htp_fp16_precision and is skipped on v68 (see RunCoshFp32OpTest).
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  EnableHtpFp16Precision(provider_options);

  std::function<void(const Ort::Session&)> check = CheckSingleQnnSubgraphForCosh;
  EPVerificationParams verification{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(kCoshChainAbsTol)};
  verification.graph_verifier = &check;
  RunQnnModelTest(build_model, provider_options, 13, verification);
}

// T11: Same partition check for a QDQ unit: Q/DQ(x) -> Cosh -> Q/DQ -> Sigmoid -> Q/DQ, all in one QNN partition.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_Between_Ops_SinglePartition) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);

  auto build_f32 = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", {1, 2, 3, 4}, GetFloatDataInRange(0.0f, 2.0f, 24));
    builder.AddNode("Cosh_node", "Cosh", {"X"}, {"cosh_out"});
    builder.MakeOutput("Y");
    builder.AddNode("Sigmoid_node", "Sigmoid", {"cosh_out"}, {"Y"});
  };

  auto build_qdq = [](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    builder.MakeInput<float>("X", {1, 2, 3, 4}, GetFloatDataInRange(0.0f, 2.0f, 24));

    const QuantParams<uint8_t> in_qparams = QuantParams<uint8_t>::Compute(0.0f, 2.0f);
    const std::string dq_in = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X", in_qparams.scale, in_qparams.zero_point);

    builder.AddNode("Cosh_node", "Cosh", {dq_in}, {"cosh_out"});

    // cosh([0, 2]) lies in [1, 3.762].
    const QuantParams<uint8_t> cosh_qparams = QuantParams<uint8_t>::Compute(0.0f, 4.0f);
    const std::string dq_cosh = AddQDQNodePair<uint8_t>(builder, "qdq_cosh", "cosh_out",
                                                        cosh_qparams.scale, cosh_qparams.zero_point);

    builder.AddNode("Sigmoid_node", "Sigmoid", {dq_cosh}, {"sigmoid_out"});
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "sigmoid_out",
                                                   output_qparams[0].scale, output_qparams[0].zero_point);
  };

  std::function<void(const Ort::Session&)> check = CheckSingleQnnSubgraphForCosh;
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

// T12: EPContext generate and reload for an 8-bit QDQ Cosh (the LUT's static table must survive the context binary).
// 1st run generates the context model, 2nd run loads and runs it. Modeled on QnnContextBinaryCacheEmbedModeTest.
TEST_F(QnnHTPBackendTests, UnaryOp_Cosh_U8_EpContext_GenerateAndReload) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  // Avoid thread creation/destruction overhead; see QnnContextBinaryCacheEmbedModeTest.
  provider_options["num_graph_prepare_threads"] = "1";
#endif

  const std::string context_model_file = "./qnn_context_binary_cosh_test.onnx";
  std::filesystem::remove(context_model_file);

  std::unordered_map<std::string, std::string> session_option_pairs;
  session_option_pairs.emplace(kOrtSessionOptionEpContextEnable, "1");
  session_option_pairs.emplace(kOrtSessionOptionEpContextFilePath, context_model_file);

  const TestInputDef<float> input_def = MakeCoshAllCodesInput<uint8_t>(1.0f, 6.0f);
  const std::string op_type = "Cosh";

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

// Runs Add(x, DQ(constant bias)) on HTP and compares against CPU EP. All nodes must be assigned to QNN EP.
template <typename BiasQType>
static void RunConstBiasDQAddOnHtp(const std::vector<int64_t>& bias_shape,
                                   const std::vector<BiasQType>& bias_q_data,
                                   float scale,
                                   BiasQType zero_point,
                                   float tolerance = 0.01f,
                                   int opset_version = 13) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";

  RunQnnModelTest(BuildConstBiasDQAddModel<BiasQType>(bias_shape, bias_q_data, scale, zero_point),
                  provider_options,
                  opset_version,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(tolerance)});
}

// Constant int32 DQ with zero zero-point: folded at compile time, result matches CPU EP.
TEST_F(QnnHTPBackendTests, ConstInt32Dequantize_Basic) {
  RunConstBiasDQAddOnHtp<int32_t>({8}, MakeInt32Ramp(8, 1000), 1e-3f, 0);
}

// Non-zero zero-points (positive and negative). Catches a sign error in the zero-point/offset handling.
TEST_F(QnnHTPBackendTests, ConstInt32Dequantize_NonZeroZeroPoint) {
  RunConstBiasDQAddOnHtp<int32_t>({8}, MakeInt32Ramp(8, 1000), 1e-3f, 7);
  RunConstBiasDQAddOnHtp<int32_t>({8}, MakeInt32Ramp(8, 1000), 1e-3f, -5);
}

// Negative values and magnitudes above 2^24 (not exactly representable in float32).
TEST_F(QnnHTPBackendTests, ConstInt32Dequantize_NegativeAndLargeValues) {
  const std::vector<int32_t> bias_q = {-33554433, -20000000, -1, 0, 1, 16777217, 20000000, 33554433};
  RunConstBiasDQAddOnHtp<int32_t>({8}, bias_q, 1e-7f, 0);
}

// Bias rank variants. The folded tensor takes its shape from the DQ input.
TEST_F(QnnHTPBackendTests, ConstInt32Dequantize_Rank1) {
  RunConstBiasDQAddOnHtp<int32_t>({16}, MakeInt32Ramp(16, 500), 1e-3f, 3);
}

TEST_F(QnnHTPBackendTests, ConstInt32Dequantize_Rank2) {
  RunConstBiasDQAddOnHtp<int32_t>({4, 8}, MakeInt32Ramp(32, 250), 1e-3f, 3);
}

TEST_F(QnnHTPBackendTests, ConstInt32Dequantize_Rank3) {
  RunConstBiasDQAddOnHtp<int32_t>({2, 3, 4}, MakeInt32Ramp(24, 250), 1e-3f, 3);
}

// Constant 8-bit DQ is folded at compile time too; result matches CPU EP.
TEST_F(QnnHTPBackendTests, ConstInt8Dequantize_Folded) {
  const std::vector<int8_t> bias_q = {-100, -50, -10, 0, 10, 50, 100, 120};
  RunConstBiasDQAddOnHtp<int8_t>({8}, bias_q, 0.05f, static_cast<int8_t>(2));
}

// Constant 16-bit unsigned DQ with a non-zero zero-point is folded at compile time; result matches CPU EP.
TEST_F(QnnHTPBackendTests, ConstUInt16Dequantize_Folded) {
  const std::vector<uint16_t> bias_q = {0, 100, 1000, 20000, 32768, 40000, 60000, 65535};
  // 16-bit DequantizeLinear inputs require opset 21.
  // Small scale keeps dequantized values within about +/-3.3. With 1e-3 they reach about +/-33, where fp16 spacing
  // (0.03125) exceeds the tolerance and the HTP fp16 Add rounds differently from the CPU EP.
  RunConstBiasDQAddOnHtp<uint16_t>({8}, bias_q, 1e-4f, static_cast<uint16_t>(32768), 0.01f, /*opset_version=*/21);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif
