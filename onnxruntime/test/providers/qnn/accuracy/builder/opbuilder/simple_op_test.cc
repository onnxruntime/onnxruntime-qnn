// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <gsl/gsl>
#include "gtest/gtest.h"
#include "QnnOpDef.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/and_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/boolean_graph_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/not_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/or_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/xor_specs.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/abs_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/ceil_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/exp_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/floor_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/log_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/neg_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/round_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sign_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sqrt_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/unary_qdq_utils.h"

namespace onnxruntime {
namespace test {

namespace {

template <typename Spec>
void RunBooleanAccuracy(const Spec& spec, const std::string& op, const std::string& qnn_op) {
  std::vector<TestInputDef<bool>> inputs;
  for (size_t i = 0; i < spec.input_shapes.size(); ++i) {
    inputs.emplace_back(spec.input_shapes[i], false, spec.input_data[i]);
  }
  const auto model = BuildOpTestCase<bool>(op + "_node", op, inputs, {}, {});
  ProviderOptions options{{"backend_type", "htp"}};
  // Dump options add a structural oracle without changing legacy input, precision,
  // quantization, assignment or the broad Linux ARM64 <=v68 helper skip.
  auto& test_env = QNNTestEnvironment::GetInstance();
  std::optional<QnnScopedTempDir> scratch;
  // RunQnnModelTest redirects JSON dumping to this same path in diagnostic mode.
  const auto dump_dir = test_env.dump_json() ? test_env.CreateTestcaseDirs() : scratch.emplace().path();
  const auto is_graph_dump = [](const std::filesystem::directory_entry& entry) {
    return entry.is_regular_file() && entry.path().extension() == ".json" &&
           entry.path().stem().string().find("_tensor_log") == std::string::npos;
  };
  std::map<std::filesystem::path, std::filesystem::file_time_type> previous_dumps;
  if (test_env.dump_json()) {
    for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
      if (is_graph_dump(entry)) {
        previous_dumps.emplace(entry.path(), entry.last_write_time());
      }
    }
  }
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = dump_dir.string();
  const std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
      if (!is_graph_dump(entry)) continue;
      const auto previous = previous_dumps.find(entry.path());
      if (previous == previous_dumps.end() || previous->second != entry.last_write_time()) {
        files.push_back(entry.path());
      }
    }
    ASSERT_EQ(files.size(), 1u) << dump_dir;
    std::ifstream stream(files.front());
    ASSERT_TRUE(stream.is_open()) << files.front();
    const auto graph = nlohmann::json::parse(stream, nullptr, /*allow_exceptions=*/false);
    ASSERT_FALSE(graph.is_discarded()) << files.front();
    AssertBooleanGraph(graph.at("graph"), spec, qnn_op);
  };
  // BOOL output verification uses exact equality; the legacy configured 1e-5
  // absolute tolerance is preserved and is unused by the Boolean verifier.
  RunQnnModelTest(model, options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All,
                                       ElementwiseAbsoluteVerifier(1e-5f), &check_graph});
}

}  // namespace

class QnnAcc_Not_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<NotSpec> {};
TEST_P(QnnAcc_Not_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "Not", QNN_OP_ELEMENT_WISE_NOT); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_Not_AccuracyTest, ::testing::ValuesIn(kNotSpecs),
                         [](const ::testing::TestParamInfo<NotSpec>& info) { return std::string(info.param.name); });

class QnnAcc_And_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<AndSpec> {};
TEST_P(QnnAcc_And_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "And", QNN_OP_ELEMENT_WISE_AND); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_And_AccuracyTest, ::testing::ValuesIn(kAndSpecs),
                         [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

class QnnAcc_Xor_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<XorSpec> {};
TEST_P(QnnAcc_Xor_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "Xor", QNN_OP_ELEMENT_WISE_XOR); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_Xor_AccuracyTest, ::testing::ValuesIn(kXorSpecs),
                         [](const ::testing::TestParamInfo<XorSpec>& info) { return std::string(info.param.name); });

class QnnAcc_Or_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<OrSpec> {};
TEST_P(QnnAcc_Or_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "Or", QNN_OP_ELEMENT_WISE_OR); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_Or_AccuracyTest, ::testing::ValuesIn(kOrSpecs),
                         [](const ::testing::TestParamInfo<OrSpec>& info) { return std::string(info.param.name); });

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

// Reuse legacy HTP setup, including platform discovery before architecture skips.
class QnnAcc_LeakyRelu_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<LeakyReluSpec> {};

TEST_P(QnnAcc_LeakyRelu_AccuracyTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options;
  options["backend_type"] = "htp";
  options["offload_graph_io_quantization"] = "0";
  // Preserve helper-default skips before creating graph-dump artifacts.
  if (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto temporary = std::filesystem::temp_directory_path() / ("qnn_leakyrelu_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove_all(path, error);
    }
  } cleanup{temporary};
  // Existing helper dump mode selects its maintained testcase directory.
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temporary;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const TestInputDef<float> input(spec.shape, false, spec.input_data);
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("alpha", spec.alpha)};
  auto reference = BuildOpTestCase<float>("LeakyRelu_node", "LeakyRelu", {input}, {}, attrs);

  // Helper defaults preserve legacy tolerance/verifier and Linux ARM64 V68 skips.
  if (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    auto build = BuildQDQOpTestCase<uint8_t>("LeakyRelu_node", "LeakyRelu", {input}, {}, attrs);
    GetTestQDQModelFn<uint8_t> checked_build = [build, &spec](ModelTestBuilder& model, std::vector<QuantParams<uint8_t>>& output_params) {
      ASSERT_EQ(output_params.size(), 1u);
      const auto expected = MakeLeakyReluOutputQuantParams(spec);
      // Compare derived Snapshot metadata to the real CPU reference range.
      EXPECT_FLOAT_EQ(output_params[0].scale, expected.scale);
      EXPECT_EQ(output_params[0].zero_point, expected.zero_point);
      build(model, output_params);
    };
    TestQDQModelAccuracy(reference, checked_build, options, spec.opset, ExpectedEPNodeAssignment::All);
  } else {
    auto half_input = ConvertToFP16InputDef(input);
    TestFp16ModelAccuracy(reference,
                          BuildOpTestCase<Ort::Float16_t>("LeakyRelu_node", "LeakyRelu", {half_input}, {}, attrs),
                          options, spec.opset, ExpectedEPNodeAssignment::All);
  }
  if (::testing::Test::HasFailure()) return;
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos) {
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u);
  std::ifstream stream(dumps.front());
  ASSERT_TRUE(stream.good());
  nlohmann::json graph;
  stream >> graph;
  AssertLeakyReluGraph(graph, spec, true);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_LeakyRelu_AccuracyTest, ::testing::ValuesIn(kLeakyReluSpecs),
    [](const ::testing::TestParamInfo<LeakyReluSpec>& info) { return std::string(info.param.name); });

namespace {

template <typename QType>
void RunUnaryQDQAccuracy(const GetTestModelFn& f32, const GetTestQDQModelFn<QType>& qdq,
                         ProviderOptions options, int opset, QDQTolerance tolerance,
                         const std::function<void(const nlohmann::json&)>& assert_graph) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  const auto owned_dir = std::filesystem::temp_directory_path() /
                         ("qnn_unary_accuracy_" + std::string(info->test_suite_name()) + "." + info->name());
  std::error_code ec;
  std::filesystem::remove_all(owned_dir, ec);
  ASSERT_TRUE(std::filesystem::create_directories(owned_dir, ec)) << ec.message();
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(owned_dir, ec); });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = owned_dir.string();
  // Respect the maintained helper's explicit QNN_DUMP_JSON behavior without
  // changing the environment/artifact root or cleaning its retained output.
  const auto actual_dir = QNNTestEnvironment::GetInstance().dump_json()
                              ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                              : owned_dir;
  TestQDQModelAccuracy(f32, qdq, options, opset, ExpectedEPNodeAssignment::All, tolerance);
  // The helper's __aarch64__-only v68 skip must propagate before graph checks.
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(actual_dir)) {
    if (entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log") == std::string::npos) {
      files.push_back(entry.path());
    }
  }
  ASSERT_EQ(files.size(), 1u) << "Expected the actual compiled unary graph in " << actual_dir;
  std::ifstream stream(files[0]);
  ASSERT_TRUE(stream.is_open());
  nlohmann::json json;
  ASSERT_NO_THROW(stream >> json);
  ASSERT_NO_FATAL_FAILURE(assert_graph(json));
}

void AssertAbsZeroAndSignedReference(const AbsSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildUnaryFp32Model("Abs", spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "abs_signed_reference", model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(info.GetElementCount(), 6u);
  const std::vector<float> expected{10.0f, 2.0f, 0.0f, 0.0f, 2.0f, 10.0f};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(outputs[0].GetTensorData<float>()[i], expected[i]);
  }
  // HTP output was checked by the normal QDQ oracle above. This scenario
  // includes zero/signed inputs; QDQ does not preserve a negative-zero sign bit.
}

}  // namespace

class QnnAcc_Abs_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Abs_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kAbsQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Abs", spec), BuildUnaryQDQModel<uint8_t>("Abs", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

TEST_F(QnnAcc_Abs_AccuracyTest, QDQU16_Legacy) {
  const auto& spec = kAbsQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  RunUnaryQDQAccuracy<uint16_t>(BuildUnaryFp32Model("Abs", spec), BuildUnaryQDQModel<uint16_t>("Abs", spec, output_params),
                                MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                                [&spec = spec, &output_params](const nlohmann::json& graph) {
                                  AssertUnaryQDQGraph(graph, spec, *output_params);
                                });
}

TEST_F(QnnAcc_Abs_AccuracyTest, QDQU8_ZeroAndSignedValues) {
  const auto& spec = kAbsQDQU8ZeroAndSignedValuesSpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Abs", spec), BuildUnaryQDQModel<uint8_t>("Abs", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  AssertAbsZeroAndSignedReference(spec);
}

class QnnAcc_Neg_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Neg_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kNegQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Neg", spec), BuildUnaryQDQModel<uint8_t>("Neg", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

class QnnAcc_Sign_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Sign_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kSignQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Sign", spec), BuildUnaryQDQModel<uint8_t>("Sign", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

TEST_F(QnnAcc_Sign_AccuracyTest, QDQU16_Legacy) {
  const auto& spec = kSignQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  RunUnaryQDQAccuracy<uint16_t>(BuildUnaryFp32Model("Sign", spec), BuildUnaryQDQModel<uint16_t>("Sign", spec, output_params),
                                MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                                [&spec = spec, &output_params](const nlohmann::json& graph) {
                                  AssertUnaryQDQGraph(graph, spec, *output_params);
                                });
}

class QnnAcc_Round_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Round_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kRoundQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Round", spec), BuildUnaryQDQModel<uint8_t>("Round", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

class QnnAcc_Ceil_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Ceil_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kCeilQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Ceil", spec), BuildUnaryQDQModel<uint8_t>("Ceil", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, GetV79OrLaterTieRoundingTolerance(11),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

TEST_F(QnnAcc_Ceil_AccuracyTest, QDQU16_Legacy) {
  const auto& spec = kCeilQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  RunUnaryQDQAccuracy<uint16_t>(BuildUnaryFp32Model("Ceil", spec), BuildUnaryQDQModel<uint16_t>("Ceil", spec, output_params),
                                MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                                [&spec = spec, &output_params](const nlohmann::json& graph) {
                                  AssertUnaryQDQGraph(graph, spec, *output_params);
                                });
}

class QnnAcc_Floor_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Floor_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kFloorQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Floor", spec), BuildUnaryQDQModel<uint8_t>("Floor", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

class QnnAcc_Exp_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Exp_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kExpQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Exp", spec), BuildUnaryQDQModel<uint8_t>("Exp", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

class QnnAcc_Log_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Log_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kLogQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Log", spec), BuildUnaryQDQModel<uint8_t>("Log", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

TEST_F(QnnAcc_Log_AccuracyTest, QDQU16_Legacy) {
  const auto& spec = kLogQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  RunUnaryQDQAccuracy<uint16_t>(BuildUnaryFp32Model("Log", spec), BuildUnaryQDQModel<uint16_t>("Log", spec, output_params),
                                MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                                [&spec = spec, &output_params](const nlohmann::json& graph) {
                                  AssertUnaryQDQGraph(graph, spec, *output_params);
                                });
}

class QnnAcc_Sqrt_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Sqrt_AccuracyTest, QDQU8_Legacy) {
  const auto& spec = kSqrtQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  RunUnaryQDQAccuracy<uint8_t>(BuildUnaryFp32Model("Sqrt", spec), BuildUnaryQDQModel<uint8_t>("Sqrt", spec, output_params),
                               MakeUnaryQDQProviderOptions(), spec.opset, QDQTolerance(),
                               [&spec = spec, &output_params](const nlohmann::json& graph) {
                                 AssertUnaryQDQGraph(graph, spec, *output_params);
                               });
}

}  // namespace test
}  // namespace onnxruntime

#endif
