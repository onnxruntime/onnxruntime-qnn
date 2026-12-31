// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/array_feature_extractor/array_feature_extractor_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename DataType>
GetTestModelFn BuildArrayFeatureExtractorAccuracyModel(const ArrayFeatureExtractorSpec& spec) {
  std::vector<DataType> values;
  values.reserve(spec.input_data.size());
  for (double value : spec.input_data) values.push_back(static_cast<DataType>(value));
  return [spec, values](ModelTestBuilder& model) {
    model.MakeInput<DataType>("input", spec.input_shape, values);
    if (spec.static_indices) {
      model.MakeInitializer<int64_t>("indices", spec.indices_shape, spec.indices);
    } else {
      model.MakeInput<int64_t>("indices", spec.indices_shape, spec.indices);
    }
    model.MakeOutput("output");
    model.AddNode("afe_node", "ArrayFeatureExtractor", {"input", "indices"}, {"output"},
                  kArrayFeatureExtractorMlDomain, {});
    auto* opset = model.model_.add_opset_import();
    opset->set_domain(kArrayFeatureExtractorMlDomain);
    opset->set_version(kArrayFeatureExtractorMlOpset);
  };
}

// Preserve the legacy QNN-only oracle and its absence of the general helper's
// broad ARM64 V68 skip. CPU ArrayFeatureExtractor rejects negative indices.
void RunArrayFeatureExtractorNegativeIndicesAccuracy(const GetTestModelFn& build, ProviderOptions options,
                                                     const std::function<void()>& AssertArrayFeatureExtractorDumpedGraph) {
  ModelTestBuilder model;
  build(model);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", 9}, {kMSDomain, 1}}) {
    auto* opset = model.model_.add_opset_import();
    opset->set_domain(domain);
    opset->set_version(version);
  }
  model.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string data;
  model.model_.SerializeToString(&data);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  TryEnableQNNSaver(options);
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisteredEpDeviceUniquePtr ep_device;
  const std::string registration = "QNNExecutionProvider";
  RegisterQnnEpLibrary(ep_device, session_options, registration, options);
  ScopedOrtSession session(std::move(ep_device),
                           Ort::Session(*GetOrtEnv(), data.data(), data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(session.session(), registration, ExpectedEPNodeAssignment::All));
  ASSERT_NO_FATAL_FAILURE(AssertArrayFeatureExtractorDumpedGraph());
  Ort::RunOptions run_options;
  run_options.SetRunTag("QNN_EP_TestLogID");
  std::vector<Ort::Value> outputs;
  RunWithEP(session.session(), run_options, model.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  EXPECT_EQ(info.GetShape(), (std::vector<int64_t>{3, 2}));
  const std::vector<int32_t> expected{2, 3, 6, 7, 10, 11};
  ASSERT_EQ(info.GetElementCount(), expected.size());
  EXPECT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  const auto* actual = outputs[0].GetTensorData<int32_t>();
  for (size_t i = 0; i < expected.size(); ++i) EXPECT_EQ(actual[i], expected[i]) << "index " << i;
}

void RunArrayFeatureExtractorAccuracy(const ArrayFeatureExtractorSpec& spec) {
  // Keep hardware-only scenarios registered so exact Snapshot fallback IDs
  // remain visible. This reproduces the legacy no-execution policy on x86 Linux.
#if defined(__linux__) && !defined(__aarch64__)
  if (spec.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    GTEST_SKIP() << "Legacy Float32 ArrayFeatureExtractor requires real HTP hardware";
  }
#endif
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  if (!spec.qnn_only) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  auto& test_environment = QNNTestEnvironment::GetInstance();
  const bool use_diagnostic_directory = !spec.qnn_only && test_environment.dump_json();
  std::filesystem::path directory;
  if (use_diagnostic_directory) {
    // RunQnnModelTest writes to the test's diagnostic directory in dump mode.
    directory = test_environment.CreateTestcaseDirs();
  } else {
    const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    directory = std::filesystem::temp_directory_path() / ("qnn_array_feature_extractor_accuracy_" + slot);
    ASSERT_TRUE(std::filesystem::create_directory(directory));
  }
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      if (!directory.empty()) {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
      }
    }
  } cleanup{use_diagnostic_directory ? std::filesystem::path{} : directory};
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const auto GetArrayFeatureExtractorGraphDumpTimes = [&directory] {
    std::map<std::filesystem::path, std::filesystem::file_time_type> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.is_regular_file() && entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.emplace(entry.path(), entry.last_write_time());
      }
    }
    return dumps;
  };
  // Keep earlier diagnostic files and only check dumps from this session.
  const auto previous_dumps = GetArrayFeatureExtractorGraphDumpTimes();
  const auto AssertArrayFeatureExtractorDumpedGraph = [&] {
    std::vector<std::filesystem::path> dumps;
    for (const auto& [path, last_write_time] : GetArrayFeatureExtractorGraphDumpTimes()) {
      const auto previous = previous_dumps.find(path);
      if (previous == previous_dumps.end() || previous->second != last_write_time) {
        dumps.push_back(path);
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    AssertArrayFeatureExtractorGraph(graph, spec, "input", "indices", "output");
  };
  GetTestModelFn build;
  if (spec.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    build = BuildArrayFeatureExtractorAccuracyModel<float>(spec);
  } else if (spec.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    build = BuildArrayFeatureExtractorAccuracyModel<int64_t>(spec);
  } else {
    build = BuildArrayFeatureExtractorAccuracyModel<int32_t>(spec);
  }
  if (spec.qnn_only) {
    RunArrayFeatureExtractorNegativeIndicesAccuracy(build, options, AssertArrayFeatureExtractorDumpedGraph);
  } else {
    std::function<void(const Ort::Session&)> AssertArrayFeatureExtractorSessionGraph = [&](const Ort::Session&) { AssertArrayFeatureExtractorDumpedGraph(); };
    RunQnnModelTest(build, options, kArrayFeatureExtractorOnnxOpset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3f), &AssertArrayFeatureExtractorSessionGraph});
  }
}

}  // namespace

class QnnAcc_ArrayFeatureExtractor_AccuracyTest : public QnnHTPBackendTests,
                                                  public ::testing::WithParamInterface<ArrayFeatureExtractorSpec> {};

TEST_P(QnnAcc_ArrayFeatureExtractor_AccuracyTest, Case) {
  RunArrayFeatureExtractorAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ArrayFeatureExtractor_AccuracyTest, ::testing::ValuesIn(kArrayFeatureExtractorParitySpecs),
    [](const ::testing::TestParamInfo<ArrayFeatureExtractorSpec>& info) { return std::string(info.param.name); });

class QnnAcc_ArrayFeatureExtractor_Accuracy_EnhancementTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_ArrayFeatureExtractor_Accuracy_EnhancementTest, Int32_DynamicInt64Indices) {
  RunArrayFeatureExtractorAccuracy(kArrayFeatureExtractorDynamicIntegerSpec);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
