// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)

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
#endif  // Accuracy tier

// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardswish_utils.h"
namespace onnxruntime::test {
class QnnAcc_SimpleOp_Accuracy_G04Test : public QnnHTPBackendTests {};
}  // namespace onnxruntime::test

namespace onnxruntime::test {
namespace {

inline void AssertHardSwishDumpGraph(const std::filesystem::path& directory, const HardSwishSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertHardSwishGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
void RunHardSwishFp32Accuracy(const HardSwishSpec& spec) {
  auto options = MakeHardSwishProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  QNN_SKIP_TEST_ON_ARM64("Fails on ARM64/AARCH64");
  RunQnnModelTest(BuildHardSwishFp32Model(spec), options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.004f)});
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  AssertHardSwishDumpGraph(directory, spec);
}
}  // namespace
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSwish_FP32) {
  RunHardSwishFp32Accuracy(GetHardSwishSpec("UnaryOp_HardSwish_FP32"));
}
}  // namespace onnxruntime::test

#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#include <filesystem>
#include <cstring>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/relu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sigmoid_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/tanh_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/elu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/softplus_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardswish_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardsigmoid_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/gelu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/prelu_utils.h"

namespace onnxruntime::test {
namespace {
inline GetTestQDQModelFn<uint8_t> BuildReluQDQU8Model(const ReluSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Relu_node", "Relu", {MakeReluInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint8_t> BuildSigmoidQDQU8Model(const SigmoidSpec& spec) {
  if (std::string(spec.name) == "Sigmoid_U16In_U8Out_Mixed") {
    return [spec](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
      const auto input_def = MakeSigmoidInput(spec);
      MakeTestInput<float>(builder, "input", input_def);
      const auto params = GetTestInputQuantParams<uint16_t>(input_def);
      const auto input = AddQDQNodePair<uint16_t>(builder, "qdq_in", "input", params.scale, params.zero_point);
      builder.AddNode("Sigmoid", "Sigmoid", {input}, {"Y"});
      AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "Y", output_qparams[0].scale, output_qparams[0].zero_point);
    };
  }
  return BuildQDQOpTestCase<uint8_t>("Sigmoid_node", "Sigmoid", {MakeSigmoidInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
template <typename QType = uint16_t>
inline GetTestQDQModelFn<QType> BuildSigmoidQDQU16Model(const SigmoidSpec& spec) {
  if (std::string(spec.name) == "Sigmoid_U16In_U8Out_Mixed") {
    return [spec](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& output_qparams) {
      const auto input_def = MakeSigmoidInput(spec);
      MakeTestInput<float>(builder, "input", input_def);
      const auto params = GetTestInputQuantParams<uint16_t>(input_def);
      const auto input = AddQDQNodePair<uint16_t>(builder, "qdq_in", "input", params.scale, params.zero_point);
      builder.AddNode("Sigmoid", "Sigmoid", {input}, {"Y"});
      AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_out", "Y", output_qparams[0].scale, output_qparams[0].zero_point);
    };
  }
  return BuildQDQOpTestCase<QType>("Sigmoid_node", "Sigmoid", {MakeSigmoidInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint8_t> BuildTanhQDQU8Model(const TanhSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Tanh_node", "Tanh", {MakeTanhInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint16_t> BuildTanhQDQU16Model(const TanhSpec& spec) {
  return BuildQDQOpTestCase<uint16_t>("Tanh_node", "Tanh", {MakeTanhInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint8_t> BuildEluQDQU8Model(const EluSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Elu_node", "Elu", {MakeEluInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint16_t> BuildEluQDQU16Model(const EluSpec& spec) {
  return BuildQDQOpTestCase<uint16_t>("Elu_node", "Elu", {MakeEluInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint16_t> BuildSoftplusQDQU16Model(const SoftplusSpec& spec) {
  return BuildQDQOpTestCase<uint16_t>("Softplus_node", "Softplus", {MakeSoftplusInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint8_t> BuildHardSwishQDQU8Model(const HardSwishSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("HardSwish_node", "HardSwish", {MakeHardSwishInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint16_t> BuildHardSwishQDQU16Model(const HardSwishSpec& spec) {
  return BuildQDQOpTestCase<uint16_t>("HardSwish_node", "HardSwish", {MakeHardSwishInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestModelFn BuildHardSigmoidFp16Model(const HardSigmoidSpec& spec) {
  return BuildOpTestCase<Ort::Float16_t>("HardSigmoid_node", "HardSigmoid", {ConvertToFP16InputDef(MakeHardSigmoidInput(spec))}, {}, MakeHardSigmoidAttributes(spec), spec.domain);
}
inline GetTestQDQModelFn<uint8_t> BuildHardSigmoidQDQU8Model(const HardSigmoidSpec& spec) {
  if (std::string(spec.name) == "HardSigmoidMul_QU16_ScaleOverride") {
    return [spec](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
      const auto input_def = MakeHardSigmoidInput(spec);
      MakeTestInput<float>(builder, "input", input_def);
      const auto params = GetTestInputQuantParams<uint8_t>(input_def);
      const auto input = AddQDQNodePair<uint8_t>(builder, "input_qdq", "input", params.scale, params.zero_point, true);
      builder.AddNode("HardSigmoid", "HardSigmoid", {input}, {"hsig_out"});
      const auto activation = AddQDQNodePair<uint8_t>(builder, "hsig_qdq", "hsig_out", 1.0f / 65536.0f, static_cast<uint8_t>(0), true);
      builder.AddNode("Mul", "Mul", {input, activation}, {"mul_out"});
      AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "output_qdq", "mul_out", output_qparams[0].scale, output_qparams[0].zero_point, true);
    };
  }
  return BuildQDQOpTestCase<uint8_t>("HardSigmoid_node", "HardSigmoid", {MakeHardSigmoidInput(spec)}, {}, MakeHardSigmoidAttributes(spec), spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint8_t> BuildGeluQDQU8Model(const GeluSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Gelu_node", "Gelu", {MakeGeluInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
inline GetTestQDQModelFn<uint16_t> BuildGeluQDQU16Model(const GeluSpec& spec) {
  return BuildQDQOpTestCase<uint16_t>("Gelu_node", "Gelu", {MakeGeluInput(spec)}, {}, {}, spec.domain, spec.contrib_qdq);
}
void AssertPReluModelSlopePayload(const ModelTestBuilder& builder, const PReluSpec& spec) {
  if (std::string(spec.name) != "BinaryOp_PRelu_StaticSlopes") return;
  const auto& graph = builder.model_.graph();
  const ONNX_NAMESPACE::TensorProto* slope = nullptr;
  for (const auto& initializer : graph.initializer())
    if (initializer.name() == "quant_input_defs_1") {
      ASSERT_EQ(slope, nullptr);
      slope = &initializer;
    }
  ASSERT_NE(slope, nullptr);
  EXPECT_EQ(slope->data_type(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  EXPECT_EQ(std::vector<int64_t>(slope->dims().begin(), slope->dims().end()), spec.shape);
  for (const auto& input : graph.input()) EXPECT_NE(input.name(), slope->name());
  const auto expected = GetFloatDataInRange(-1.0f, 1.0f, 8);
  std::vector<float> actual;
  if (!slope->raw_data().empty()) {
    ASSERT_EQ(slope->raw_data().size(), expected.size() * sizeof(float));
    actual.resize(expected.size());
    std::memcpy(actual.data(), slope->raw_data().data(), slope->raw_data().size());
  } else
    actual.assign(slope->float_data().begin(), slope->float_data().end());
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(actual, expected);
  const ONNX_NAMESPACE::NodeProto* quantize = nullptr;
  for (const auto& node : graph.node())
    if (node.name() == "qdq_in1_q") {
      ASSERT_EQ(quantize, nullptr);
      quantize = &node;
    }
  ASSERT_NE(quantize, nullptr);
  ASSERT_EQ(quantize->input_size(), 3);
  EXPECT_EQ(quantize->op_type(), "QuantizeLinear");
  EXPECT_EQ(quantize->input(0), slope->name());
  // These are actual model initializer bytes. The real QNN static role,
  // qparams/edges and execution are asserted separately; JSON omits QNN bytes.
  const auto params = GetTestInputQuantParams<uint8_t>(MakePReluInputs(spec)[1]);
  std::vector<uint8_t> actual_quantized(actual.size()), expected_quantized(expected.size());
  QuantizeValues<float, uint8_t>(actual, actual_quantized, spec.shape, gsl::span<const float>(&params.scale, 1), gsl::span<const uint8_t>(&params.zero_point, 1), std::nullopt);
  QuantizeValues<float, uint8_t>(expected, expected_quantized, spec.shape, gsl::span<const float>(&params.scale, 1), gsl::span<const uint8_t>(&params.zero_point, 1), std::nullopt);
  EXPECT_EQ(actual_quantized, expected_quantized);
}
inline GetTestQDQModelFn<uint8_t> BuildPReluQDQU8Model(const PReluSpec& spec) {
  const auto model = BuildQDQOpTestCase<uint8_t>("PRelu_node", "PRelu", MakePReluInputs(spec), {}, {});
  return [model, spec](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_params) {
    model(builder, output_params);
    AssertPReluModelSlopePayload(builder, spec);
  };
}
inline void AssertPReluDumpGraph(const std::filesystem::path& directory, const PReluSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertPReluGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
inline void AssertGeluDumpGraph(const std::filesystem::path& directory, const GeluSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertGeluGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
inline void AssertHardSigmoidDumpGraph(const std::filesystem::path& directory, const HardSigmoidSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertHardSigmoidGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}

inline void AssertSoftplusDumpGraph(const std::filesystem::path& directory, const SoftplusSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertSoftplusGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
inline void AssertEluDumpGraph(const std::filesystem::path& directory, const EluSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertEluGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
inline void AssertTanhDumpGraph(const std::filesystem::path& directory, const TanhSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertTanhGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
inline void AssertSigmoidDumpGraph(const std::filesystem::path& directory, const SigmoidSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertSigmoidGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
inline void AssertReluDumpGraph(const std::filesystem::path& directory, const ReluSpec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertReluGraph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u) << "Exactly one real QNN graph must be emitted";
}
void RunReluQDQU8Accuracy(const ReluSpec& spec) {
  auto options = MakeReluProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertReluDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildReluFp32Model(spec), BuildReluQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunSigmoidQDQU16Accuracy(const SigmoidSpec& spec) {
  auto options = MakeSigmoidProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertSigmoidDumpGraph(directory, spec); };
  if (std::string(spec.name) == "Sigmoid_U16In_U8Out_Mixed") {
    TestQDQModelAccuracy(BuildSigmoidFp32Model(spec), BuildSigmoidQDQU16Model<uint8_t>(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                         QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
  } else {
    TestQDQModelAccuracy(BuildSigmoidFp32Model(spec), BuildSigmoidQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                         QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
  }
}
void RunSigmoidQDQU8Accuracy(const SigmoidSpec& spec) {
  auto options = MakeSigmoidProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertSigmoidDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildSigmoidFp32Model(spec), BuildSigmoidQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunTanhQDQU16Accuracy(const TanhSpec& spec) {
  auto options = MakeTanhProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertTanhDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildTanhFp32Model(spec), BuildTanhQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunTanhQDQU8Accuracy(const TanhSpec& spec) {
  auto options = MakeTanhProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertTanhDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildTanhFp32Model(spec), BuildTanhQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunEluQDQU16Accuracy(const EluSpec& spec) {
  auto options = MakeEluProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertEluDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildEluFp32Model(spec), BuildEluQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunEluQDQU8Accuracy(const EluSpec& spec) {
  auto options = MakeEluProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertEluDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildEluFp32Model(spec), BuildEluQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunSoftplusQDQU16Accuracy(const SoftplusSpec& spec) {
  auto options = MakeSoftplusProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertSoftplusDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildSoftplusFp32Model(spec), BuildSoftplusQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunSoftplusQDQU8Accuracy(const SoftplusSpec& spec) {
  auto options = MakeSoftplusProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertSoftplusDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildSoftplusFp32Model(spec), BuildSoftplusQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}

void RunHardSwishQDQU16Accuracy(const HardSwishSpec& spec) {
  auto options = MakeHardSwishProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertHardSwishDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildHardSwishFp32Model(spec), BuildHardSwishQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunHardSwishQDQU8Accuracy(const HardSwishSpec& spec) {
  auto options = MakeHardSwishProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertHardSwishDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildHardSwishFp32Model(spec), BuildHardSwishQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunHardSigmoidFp16Accuracy(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  TestFp16ModelAccuracy(BuildHardSigmoidFp32Model(spec), BuildHardSigmoidFp16Model(spec), options, spec.opset,
                        ExpectedEPNodeAssignment::All, 0.004f);
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  AssertHardSigmoidDumpGraph(directory, spec);
}
void RunHardSigmoidFp32Accuracy(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  RunQnnModelTest(BuildHardSigmoidFp32Model(spec), options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.004f)});
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  AssertHardSigmoidDumpGraph(directory, spec);
}
void RunHardSigmoidQDQU16Accuracy(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertHardSigmoidDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildHardSigmoidFp32Model(spec), BuildHardSigmoidQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunHardSigmoidQDQU8Accuracy(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertHardSigmoidDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildHardSigmoidFp32Model(spec), BuildHardSigmoidQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunGeluQDQU16Accuracy(const GeluSpec& spec) {
  auto options = MakeGeluProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertGeluDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildGeluFp32Model(spec), BuildGeluQDQU16Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunGeluQDQU8Accuracy(const GeluSpec& spec) {
  auto options = MakeGeluProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertGeluDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildGeluFp32Model(spec), BuildGeluQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
void RunPReluQDQU8Accuracy(const PReluSpec& spec) {
  auto options = MakePReluProviderOptions(spec);
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_accuracy_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) { AssertPReluDumpGraph(directory, spec); };
  TestQDQModelAccuracy(BuildPReluFp32Model(spec), BuildPReluQDQU8Model(spec), options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance(), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}
}  // namespace
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Relu) {
  RunReluQDQU8Accuracy(GetReluSpec("UnaryOp_Relu"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, DedicatedOpType_Relu) {
  RunReluQDQU8Accuracy(GetReluSpec("DedicatedOpType_Relu"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Sigmoid) {
  RunSigmoidQDQU8Accuracy(GetSigmoidSpec("UnaryOp_Sigmoid"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Sigmoid_U16) {
  RunSigmoidQDQU16Accuracy(GetSigmoidSpec("UnaryOp_Sigmoid_U16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, DedicatedOpType_Sigmoid) {
  RunSigmoidQDQU8Accuracy(GetSigmoidSpec("DedicatedOpType_Sigmoid"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, Sigmoid_U16In_U8Out_Mixed) {
  RunSigmoidQDQU16Accuracy(GetSigmoidSpec("Sigmoid_U16In_U8Out_Mixed"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Tanh) {
  RunTanhQDQU8Accuracy(GetTanhSpec("UnaryOp_Tanh"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Tanh_U16) {
  RunTanhQDQU16Accuracy(GetTanhSpec("UnaryOp_Tanh_U16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, DedicatedOpType_Tanh) {
  RunTanhQDQU8Accuracy(GetTanhSpec("DedicatedOpType_Tanh"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Elu) {
  RunEluQDQU8Accuracy(GetEluSpec("UnaryOp_Elu"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Elu_U16) {
  RunEluQDQU16Accuracy(GetEluSpec("UnaryOp_Elu_U16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, DedicatedOpType_Elu) {
  RunEluQDQU8Accuracy(GetEluSpec("DedicatedOpType_Elu"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Softplus_U8) {
  RunSoftplusQDQU8Accuracy(GetSoftplusSpec("UnaryOp_Softplus_U8"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Softplus_U16) {
  RunSoftplusQDQU16Accuracy(GetSoftplusSpec("UnaryOp_Softplus_U16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, NeuronOpType_Softplus) {
  RunSoftplusQDQU8Accuracy(GetSoftplusSpec("NeuronOpType_Softplus"));
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSwish) {
  RunHardSwishQDQU8Accuracy(GetHardSwishSpec("UnaryOp_HardSwish"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSwish_U16) {
  RunHardSwishQDQU16Accuracy(GetHardSwishSpec("UnaryOp_HardSwish_U16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_QU8) {
  RunHardSigmoidQDQU8Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_QU8"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_QU16) {
  RunHardSigmoidQDQU16Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_QU16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, HardSigmoidMul_QU16_ScaleOverride) {
  RunHardSigmoidQDQU16Accuracy(GetHardSigmoidSpec("HardSigmoidMul_QU16_ScaleOverride"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_QDQ_Supported) {
  RunHardSigmoidQDQU8Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_QDQ_Supported"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_FP32_as_FP16_Rank3Defaults) {
  RunHardSigmoidFp32Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP32_as_FP16_Rank3Defaults"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_FP32_as_FP16_Rank4CustomAttrs) {
  RunHardSigmoidFp32Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP32_as_FP16_Rank4CustomAttrs"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_FP16_Rank3Defaults) {
  RunHardSigmoidFp16Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP16_Rank3Defaults"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_HardSigmoid_FP16_Rank4CustomAttrs) {
  RunHardSigmoidFp16Accuracy(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP16_Rank4CustomAttrs"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Gelu) {
  RunGeluQDQU8Accuracy(GetGeluSpec("UnaryOp_Gelu"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, UnaryOp_Gelu_U16) {
  RunGeluQDQU16Accuracy(GetGeluSpec("UnaryOp_Gelu_U16"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, BinaryOp_PRelu_DynamicSlopes) {
  RunPReluQDQU8Accuracy(GetPReluSpec("BinaryOp_PRelu_DynamicSlopes"));
}
TEST_F(QnnAcc_SimpleOp_Accuracy_G04Test, BinaryOp_PRelu_StaticSlopes) {
  RunPReluQDQU8Accuracy(GetPReluSpec("BinaryOp_PRelu_StaticSlopes"));
}
}  // namespace onnxruntime::test
#endif  // supported HTP platforms
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && (defined(__linux__) || (defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))))
#include <cmath>
#include "test/providers/qnn/test_support/builder/opbuilder/simple/gelu_utils.h"
namespace onnxruntime::test {
namespace {
inline void AssertGeluRank3DumpGraph(const std::filesystem::path& directory, const GeluRank3Spec& spec) {
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" || entry.path().filename().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    AssertGeluRank3Graph(nlohmann::json::parse(stream), spec);
    ++count;
  }
  ASSERT_EQ(count, 1u);
}
void RunGeluRank3Accuracy(const GeluRank3Spec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildGeluRank3Model(spec), 21);
  std::vector<Ort::Value> reference, actual;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model->model_data, "gelu_rank3_reference", model->builder.feeds_, reference));
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_g04_ir_" + std::string(spec.name));
  std::filesystem::remove_all(directory);
  ASSERT_TRUE(std::filesystem::create_directories(directory));
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  auto options = MakeGeluRank3ProviderOptions();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> check_session = [&spec, &directory](const Ort::Session& session) {
    AssertGeluSessionOutputs(session, spec);
    AssertGeluRank3DumpGraph(directory, spec);
  };
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "gelu_rank3_qnn", options, ExpectedEPNodeAssignment::All,
                                         model->builder.feeds_, actual, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                         {{"session.disable_cpu_ep_fallback", "1"}}, std::nullopt, &check_session));
  ASSERT_EQ(reference.size(), 1u);
  ASSERT_EQ(actual.size(), 1u);
  const auto actual_info = actual[0].GetTensorTypeAndShapeInfo();
  const auto reference_info = reference[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(actual_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(reference_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(actual_info.GetShape(), spec.output_shape);
  ASSERT_EQ(reference_info.GetShape(), spec.output_shape);
  const float* expected = reference[0].GetTensorData<float>();
  const float* observed = actual[0].GetTensorData<float>();
  for (size_t i = 0; i < actual_info.GetElementCount(); ++i) {
    ASSERT_TRUE(std::isfinite(expected[i])) << i;
    ASSERT_TRUE(std::isfinite(observed[i])) << i;
    ASSERT_LE(std::abs(observed[i] - expected[i]), 0.0009765625f + 0.004f * std::abs(expected[i])) << "Element " << i;
  }
}
}  // namespace
class QnnAcc_SimpleOp_Accuracy_G04IrGeluTest : public QnnIrGeluHtpBackendTests {};
TEST_F(QnnAcc_SimpleOp_Accuracy_G04IrGeluTest, Rank3GeluWithTransposeConsumerIsFlattened) { RunGeluRank3Accuracy(kGeluRank3WithTransposeSpec); }
TEST_F(QnnAcc_SimpleOp_Accuracy_G04IrGeluTest, Rank3GeluWithoutTransposeConsumerIsNotFlattened) { RunGeluRank3Accuracy(kGeluRank3WithoutTransposeSpec); }
}  // namespace onnxruntime::test
#endif
