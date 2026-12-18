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

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <algorithm>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/depthtospace_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/spacetodepth_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {
namespace {

void AssertShuffleInputData(const ModelTestBuilder& builder, const char* input_name,
                            const TestInputDef<float>& definition) {
  const auto feed = builder.feeds_.find(input_name);
  ASSERT_NE(feed, builder.feeds_.end()) << input_name;
  const auto shape = feed->second.GetTensorTypeAndShapeInfo();
  EXPECT_EQ(shape.GetShape(), definition.GetShape());
  const auto& expected = definition.GetRawData();
  ASSERT_EQ(shape.GetElementCount(), expected.size());
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), feed->second.GetTensorData<float>()));
}

void AssertShuffleQDQConnectivity(const nlohmann::json& json, const char* op) {
  const auto& nodes = json.at("graph").at("nodes");
  const auto find_node = [&](const char* type, const char* edge_field = nullptr,
                             const std::string& edge = std::string{}) -> const nlohmann::json* {
    const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const auto& node) {
      if (node.at("type") != type) return false;
      if (!edge_field) return true;
      const auto& edges = node.at(edge_field);
      return std::find(edges.begin(), edges.end(), edge) != edges.end();
    });
    return it == nodes.end() ? nullptr : &*it;
  };
  const auto* shuffle = find_node(op);
  ASSERT_NE(shuffle, nullptr);
  const auto input = shuffle->at("input_names").at(0).get<std::string>();
  const auto output = shuffle->at("output_names").at(0).get<std::string>();
  const auto* before = find_node(QNN_OP_TRANSPOSE, "output_names", input);
  const auto* after = find_node(QNN_OP_TRANSPOSE, "input_names", output);
  ASSERT_NE(before, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_EQ(before->at("input_names").size(), 1u);
  EXPECT_EQ(after->at("output_names").size(), 1u);
  auto assert_perm = [](const nlohmann::json& transpose, const std::vector<uint32_t>& permutation) {
    const auto& perm = transpose.at("tensor_params").at(QNN_OP_TRANSPOSE_PARAM_PERM);
    ASSERT_EQ(perm.size(), 1u);
    EXPECT_EQ(perm.begin()->at("data"), permutation);
  };
  assert_perm(*before, {0, 2, 3, 1});
  assert_perm(*after, {0, 3, 1, 2});
  const auto quantized = before->at("input_names").at(0).get<std::string>();
  const auto dequantize_input = after->at("output_names").at(0).get<std::string>();
  const auto* q = find_node(QNN_OP_QUANTIZE, "output_names", quantized);
  const auto* dq = find_node(QNN_OP_DEQUANTIZE, "input_names", dequantize_input);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(dq, nullptr);
  AssertQnnGraphNode(*q, QNN_OP_QUANTIZE, {"quant_input_defs_0"}, {quantized});
  AssertQnnGraphNode(*dq, QNN_OP_DEQUANTIZE, {dequantize_input}, {"qdq_out_dq_out"});
}

template <typename QType, typename GraphAssertion>
void RunShuffleQDQAccuracy(int opset, const TestInputDef<float>& input, const GetTestModelFn& build_fp32,
                           const GetTestQDQModelFn<QType>& build_qdq, const char* fp32_feed, const char* qdq_feed,
                           GraphAssertion assert_graph) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_shuffle_accuracy_", diagnostics));
  const auto expected_input = GetTestInputQuantParams<QType>(input);
  // A shuffle and the identity Conv preserve the input extrema.
  const auto expected_output = GetDataQuantParams<QType>(gsl::span<const float>(input.GetRawData()));
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertCurrentGraph([&](const nlohmann::json& graph) {
      constexpr auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
      assert_graph(graph, dtype, expected_input, expected_output);
    });
  };
  const GetTestModelFn fp32 = [&](ModelTestBuilder& builder) {
    build_fp32(builder);
    AssertShuffleInputData(builder, fp32_feed, input);
  };
  const GetTestQDQModelFn<QType> qdq = [&](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params.front().scale, expected_output.scale);
    EXPECT_EQ(params.front().zero_point, expected_output.zero_point);
    build_qdq(builder, params);
    AssertShuffleInputData(builder, qdq_feed, input);
  };
  TestQDQModelAccuracy(fp32, qdq, options, opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance{}, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

template <typename QType>
void RunDepthToSpaceQDQAccuracy(const DepthToSpaceSpec& spec) {
  const auto input = MakeDepthToSpaceInput();
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      test::MakeAttribute("blocksize", kDepthToSpaceBlock), test::MakeAttribute("mode", spec.mode)};
  RunShuffleQDQAccuracy<QType>(spec.opset, input,
                               BuildOpTestCase<float>("DepthToSpace_node", "DepthToSpace", {input}, {}, attrs),
                               BuildQDQOpTestCase<QType>("DepthToSpace_node", "DepthToSpace", {input}, {}, attrs,
                                                         kOnnxDomain, std::is_same_v<QType, uint16_t>),
                               "input_defs_1_0", "quant_input_defs_0", [&](const nlohmann::json& graph, uint32_t dtype, auto input_qp, auto output_qp) {
                                 ASSERT_NO_FATAL_FAILURE(AssertDepthToSpaceGraph(graph, spec, dtype, false,
                                                                                 input_qp.scale, -static_cast<int32_t>(input_qp.zero_point),
                                                                                 output_qp.scale, -static_cast<int32_t>(output_qp.zero_point)));
                                 AssertShuffleQDQConnectivity(graph, QNN_OP_DEPTH_TO_SPACE);
                               });
}

template <typename QType>
void RunSpaceToDepthQDQAccuracy(const SpaceToDepthSpec& spec) {
  const auto input = MakeSpaceToDepthInput(spec);
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{test::MakeAttribute("blocksize", spec.block_size)};
  RunShuffleQDQAccuracy<QType>(spec.opset, input,
                               BuildOpTestCase<float>("SpaceToDepth_node", "SpaceToDepth", {input}, {}, attrs),
                               BuildQDQOpTestCase<QType>("SpaceToDepth_node", "SpaceToDepth", {input}, {}, attrs,
                                                         kOnnxDomain, std::is_same_v<QType, uint16_t>),
                               "input_defs_1_0", "quant_input_defs_0", [&](const nlohmann::json& graph, uint32_t dtype, auto input_qp, auto output_qp) {
                                 ASSERT_NO_FATAL_FAILURE(AssertSpaceToDepthGraph(graph, spec, dtype, false,
                                                                                 input_qp.scale, -static_cast<int32_t>(input_qp.zero_point),
                                                                                 output_qp.scale, -static_cast<int32_t>(output_qp.zero_point)));
                                 AssertShuffleQDQConnectivity(graph, QNN_OP_SPACE_TO_DEPTH);
                               });
}

GetTestModelFn BuildDepthToSpaceFp32ConvModel(const DepthToSpaceSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "X", MakeDepthToSpaceInput());
    AppendDepthToSpaceIdentityConv(builder, "X", "C");
    builder.AddNode("Shuffle", "DepthToSpace", {"C"}, {"Y"}, kOnnxDomain,
                    {test::MakeAttribute("blocksize", kDepthToSpaceBlock), test::MakeAttribute("mode", spec.mode)});
    builder.MakeOutput("Y");
  };
}

}  // namespace

class QnnAcc_DepthToSpace_AccuracyTest : public QnnHTPBackendTests {};
class QnnAcc_SpaceToDepth_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, QDQU8Crd) {
  RunDepthToSpaceQDQAccuracy<uint8_t>(kDepthToSpaceQDQU8Crd);
}

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, QDQU16Crd) {
  RunDepthToSpaceQDQAccuracy<uint16_t>(kDepthToSpaceQDQU16Crd);
}

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, QDQU8Dcr) {
  RunDepthToSpaceQDQAccuracy<uint8_t>(kDepthToSpaceQDQU8Dcr);
}

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, ConvQuantizedInputCrdU8) {
  const auto& spec = kDepthToSpaceConvQuantizedInputCrdU8;
  RunShuffleQDQAccuracy<uint8_t>(spec.opset, MakeDepthToSpaceInput(), BuildDepthToSpaceFp32ConvModel(spec),
                                 BuildDepthToSpaceQDQU8ConvModel(spec), "X", "X",
                                 [&](const nlohmann::json& graph, uint32_t, QuantParams<uint8_t>, QuantParams<uint8_t>) {
                                   AssertDepthToSpaceQuantizedProducerGraph(graph, spec);
                                 });
}

TEST_F(QnnAcc_SpaceToDepth_AccuracyTest, QDQU8Block2) {
  RunSpaceToDepthQDQAccuracy<uint8_t>(kSpaceToDepthQDQU8Block2);
}

TEST_F(QnnAcc_SpaceToDepth_AccuracyTest, QDQU16Block2) {
  RunSpaceToDepthQDQAccuracy<uint16_t>(kSpaceToDepthQDQU16Block2);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
