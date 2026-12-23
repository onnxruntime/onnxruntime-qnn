// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "onnxruntime_session_options_config_keys.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_utils.h"

namespace onnxruntime::test {
namespace {

GetTestModelFn BuildBernoulliModel(const BernoulliSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    builder.graph_->set_name(spec.graph_name);
    MakeTestInput<float>(builder, "prob", TestInputDef<float>(spec.shape, false, spec.probabilities));
    std::vector<ONNX_NAMESPACE::AttributeProto> attributes;
    if (spec.dtype.has_value()) {
      attributes.push_back(MakeAttribute("dtype", *spec.dtype));
    }
    builder.AddNode("Bernoulli", "Bernoulli", {"prob"}, {"out"}, kOnnxDomain, attributes);
    builder.MakeOutput("out");
  };
}

void AssertBernoulliGraphDump(const std::filesystem::path& directory, const BernoulliSpec& spec) {
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.find("_tensor_log.") == std::string::npos) {
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u) << directory;
  std::ifstream input(dumps.front());
  ASSERT_TRUE(input.is_open()) << dumps.front();
  AssertBernoulliHtpGraph(nlohmann::json::parse(input), spec);
}

template <typename T>
void AssertBernoulliSamples(const Ort::Value& output, size_t count, bool zero_probability) {
  const auto* samples = output.GetTensorData<T>();
  for (size_t i = 0; i < count; ++i) {
    EXPECT_TRUE(samples[i] == T{0} || (!zero_probability && samples[i] == T{1}))
        << "sample[" << i << "] = " << samples[i];
  }
}

void AssertBernoulliOutput(const std::vector<Ort::Value>& outputs, const BernoulliSpec& spec,
                           bool zero_probability) {
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs.front().GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetShape(), spec.shape);
  ASSERT_EQ(info.GetElementCount(), spec.probabilities.size());
  if (spec.dtype.has_value()) {
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    AssertBernoulliSamples<int32_t>(outputs.front(), info.GetElementCount(), zero_probability);
  } else {
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    AssertBernoulliSamples<float>(outputs.front(), info.GetElementCount(), zero_probability);
  }
}

void RunBernoulliAccuracy(const BernoulliSpec& spec) {
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_bernoulli_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove_all(directory, error);
    }
  } cleanup{directory};

#if defined(_WIN32)
  ProviderOptions options{{"backend_path", "QnnHtp.dll"}};
#else
  ProviderOptions options{{"backend_path", "libQnnHtp.so"}};
#endif
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildBernoulliModel(spec), spec.opset);

  Ort::SessionOptions session_options;
  session_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisteredEpDeviceUniquePtr ep;
  const std::string registration_name = kQnnExecutionProvider;
  ASSERT_NO_FATAL_FAILURE(RegisterQnnEpLibrary(ep, session_options, registration_name, options));
  ScopedOrtSession scoped(std::move(ep),
                          Ort::Session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(
      VerifyEPNodeAssignment(scoped.session(), registration_name, ExpectedEPNodeAssignment::All));
  ASSERT_NO_FATAL_FAILURE(AssertBernoulliGraphDump(directory, spec));

  auto& feeds = model->builder.feeds_;
  Ort::RunOptions run_options{nullptr};
  std::vector<Ort::Value> outputs;
  RunWithEP(scoped.session(), run_options, feeds, outputs);
  ASSERT_NO_FATAL_FAILURE(AssertBernoulliOutput(outputs, spec, /*zero_probability=*/false));

  // An all-zero probability feed has an exact reference on any random stream.
  std::fill_n(feeds.at("prob").GetTensorMutableData<float>(), spec.probabilities.size(), 0.0f);
  outputs.clear();
  RunWithEP(scoped.session(), run_options, feeds, outputs);
  AssertBernoulliOutput(outputs, spec, /*zero_probability=*/true);
}

}  // namespace

class QnnAcc_Bernoulli_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<BernoulliSpec> {};

TEST_P(QnnAcc_Bernoulli_AccuracyTest, Case) {
  RunBernoulliAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Bernoulli_AccuracyTest, ::testing::Values(kBernoulliFloat32Spec, kBernoulliInt32OutputSpec),
    [](const ::testing::TestParamInfo<BernoulliSpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
