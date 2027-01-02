// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cmath>
#include <filesystem>
#include <functional>

#include "gtest/gtest.h"
#define QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT
#include "test/providers/qnn/test_support/builder/opbuilder/inverse/inverse_utils.h"
#undef QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT

namespace onnxruntime {
namespace test {
namespace {

// Accuracy-only execution wrappers preserve effective legacy defaults.
template <typename DataType>
static void RunInverseTest(const std::vector<TestInputDef<DataType>>& input_defs,
                           const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                           ExpectedEPNodeAssignment expected_ep_assignment,
                           float fp32_abs_err = 1e-5,
                           const std::string& backend_name = "cpu",
                           int opset = 13,
                           const std::string& graph_dump_dir = "",
                           const std::function<void(const Ort::Session&)>* graph_checker = nullptr) {
  ProviderOptions provider_options;

  provider_options["backend_type"] = backend_name;
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  // HTP simulator on x86 Linux — target v73 (SM8550) so FP32 is accepted.
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8550);
#endif
  // ARM64: no soc_model override — use the device's native arch. On the CI v68
  // device (HTP arch 68) FP32 is rejected by the gate and falls back to CPU.

  if (!graph_dump_dir.empty()) {
    provider_options["dump_json_qnn_graph"] = "1";
    provider_options["json_qnn_graph_dir"] = graph_dump_dir;
  }

  ::testing::Test::RecordProperty("input_data", nlohmann::json(input_defs[0].GetRawData()).dump());

  RunQnnModelTest(BuildOpTestCase<DataType>("Inverse_node", "Inverse", input_defs, {}, attrs, kMSDomain),  // Inverse Op exist in kMSDomain
                  provider_options,
                  opset,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err), graph_checker});
}

template <typename QuantType>
static void RunQDQInverseOpTest(const TestInputDef<float>& input_defs,
                                const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                ExpectedEPNodeAssignment expected_ep_assignment,
                                QDQTolerance tolerance = QDQTolerance(),  // Default 0.4%
                                int opset = 18,
                                const std::string& graph_dump_dir = "",
                                std::function<void(const Ort::Session&)>* graph_checker = nullptr,
                                std::vector<QuantParams<QuantType>>* observed_output_params = nullptr) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  if (!graph_dump_dir.empty()) {
    provider_options["dump_json_qnn_graph"] = "1";
    provider_options["json_qnn_graph_dir"] = graph_dump_dir;
  }

  TestQDQModelAccuracy(BuildOpTestCase<float>("Inverse_node", "Inverse", {input_defs}, {}, attrs, kMSDomain),  // Inverse Op exist in kMSDomain
                       BuildQDQInverseTestCase<QuantType>({input_defs}, attrs, true, observed_output_params),
                       provider_options,
                       opset,
                       expected_ep_assignment,
                       tolerance,
                       OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                       "", {}, std::nullopt, graph_checker);
}

QDQTolerance InverseQdqTolerance(const InverseSpec& spec) {
#if defined(_M_ARM64) || defined(_M_ARM64EC)
  if (spec.shape.size() > 2) return QDQTolerance(0.008f);
#else
  QNN_TEST_UNUSED_PARAMETER(spec);
#endif
  return QDQTolerance();
}

void AssertInverseIndependentBatches(const Ort::Session& session, const InverseSpec& spec) {
  auto data = spec.data;
  const auto& shape = spec.shape;
  const auto& expected = spec.expected;
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), shape.data(), shape.size());
  const char* input_names[] = {"input_defs_1_0"};
  const char* output_names[] = {"Y"};
  const OrtValue* input_values[] = {input};
  OrtValue* raw_output = nullptr;
  Ort::ThrowOnError(Ort::GetApi().Run(session, nullptr, input_names, input_values, 1, output_names, 1, &raw_output));
  Ort::Value output{raw_output};
  ASSERT_NE(raw_output, nullptr);
  const auto info = output.GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(info.GetShape(), shape);
  ASSERT_EQ(info.GetElementCount(), expected.size());
  const float* actual = output.GetTensorData<float>();
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << i;
    EXPECT_NEAR(actual[i], expected[i], 1e-3f) << i;
  }
}

}  // namespace

// Inherit legacy availability, platform-query and helper-default skip behavior.
class QnnAcc_Inverse_AccuracyTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<InverseSpec> {};

TEST_P(QnnAcc_Inverse_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const auto input = MakeInverseInput(spec);
  // The existing helpers use this same per-test directory when QNN_DUMP_JSON
  // is enabled, so their diagnostic override cannot redirect our assertions.
  const auto graph_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  // Remove only earlier QNN dumps in this test's diagnostic directory. A
  // changed model hash must not leave a stale partition for the next run.
  for (const auto& entry : std::filesystem::directory_iterator(graph_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0) {
      ASSERT_TRUE(std::filesystem::remove(entry.path())) << entry.path();
    }
  }
  std::vector<QuantParams<uint8_t>> output_params;
  std::function<void(const Ort::Session&)> check = [&](const Ort::Session& session) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(ReadInverseQnnGraphDump(graph_dir, graph));
    if (spec.qdq) {
      ASSERT_EQ(output_params.size(), 1u);
      ASSERT_NO_FATAL_FAILURE(AssertInverseQdqGraph(graph, spec.shape,
                                                    GetTestInputQuantParams<uint8_t>(input), output_params[0]));
    } else {
      ASSERT_NO_FATAL_FAILURE(AssertInverseFloatGraph(graph, spec.shape, "input_defs_1_0", "Y"));
      if (!spec.expected.empty()) {
        ASSERT_NO_FATAL_FAILURE(AssertInverseIndependentBatches(session, spec));
      }
    }
  };
  if (spec.qdq) {
    // Observe the exact output params produced inside the unchanged three-run
    // legacy verifier; no extra reference inference or fixed qparams are used.
    RunQDQInverseOpTest<uint8_t>(input, {}, ExpectedEPNodeAssignment::All,
                                 InverseQdqTolerance(spec), 18, graph_dir.string(), &check, &output_params);
  } else {
#if defined(__linux__) && !defined(__aarch64__)
    // x86 Linux simulator targets v73 — FP32 runs on QNN EP; check the JSON graph dump.
    // Use 5e-2 tolerance: seed-2345 near-singular inputs produce ~1.3% relative error
    // on the simulator (max abs error ~0.046 on outputs near 3.6).
    RunInverseTest<float>({input}, {}, ExpectedEPNodeAssignment::All,
                          5e-2f, "htp", 13, graph_dir.string(), &check);
#elif defined(__linux__) && defined(__aarch64__)
    // ARM64 Linux CI device is HTP v68 — FP32 Inverse is rejected and falls back to CPU.
    // No QNN JSON dump is produced, so the graph checker must not be passed.
    RunInverseTest<float>({input}, {}, ExpectedEPNodeAssignment::None,
                          1e-3f, "htp", 13, graph_dir.string(), nullptr);
#else
    // Windows ARM64 CI device is not v68 — FP32 Inverse runs on QNN EP; check the JSON graph dump.
    RunInverseTest<float>({input}, {}, ExpectedEPNodeAssignment::All,
                          1e-3f, "htp", 13, graph_dir.string(), &check);
#endif
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Inverse_AccuracyTest,
    ::testing::ValuesIn([] {
      auto specs = kInverseCpuShapeSpecs;
      specs.insert(specs.end(), kInverseFp32Specs.begin(), kInverseFp32Specs.end());
      specs.insert(specs.end(), kInverseQdqSpecs.begin(), kInverseQdqSpecs.end());
      specs.insert(specs.end(), kInverseEnhancementSpecs.begin(), kInverseEnhancementSpecs.end());
      return specs;
    }()),
    [](const ::testing::TestParamInfo<InverseSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // Accuracy and legacy HTP compile gates
