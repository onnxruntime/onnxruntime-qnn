// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_utils.h"

namespace onnxruntime {
namespace test {

namespace {

// NonZero needs a variable-width CPU oracle: ordinary VerifyOutput requires
// equal shapes and cannot compare QNN's fixed-capacity padded indices.
// Keep the legacy inference/skip chain; add shape/dtype/padding assertions and
// a structural hook so an Accuracy fallback also defends its graph contract.
void RunNonZeroAccuracy(const NonZeroSpec& spec, const GetTestModelFn& build_model,
                        const std::function<void(const nlohmann::json&)>& check_graph,
                        std::vector<Ort::Value>& expected, std::vector<Ort::Value>& actual,
                        size_t output_count = 1, bool skip_fp16_on_linux_arm64 = true) {
  auto options = MakeNonZeroProviderOptions();
  ModelTestBuilder helper;
  build_model(helper);
  if (skip_fp16_on_linux_arm64) {
    // Preserve the broad legacy default for bool and QDQ as well as float.
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const std::unordered_map<std::string, int> domain_to_version{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : domain_to_version) {
    auto* opset = helper.model_.add_opset_import();
    opset->set_domain(domain);
    opset->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  ASSERT_TRUE(helper.model_.SerializeToString(&model_data));

  std::filesystem::path directory;
  if (check_graph) {
    const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    directory = std::filesystem::temp_directory_path() / ("qnn_nonzero_accuracy_" + slot);
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = directory.string();
  }
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      if (!directory.empty()) {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
      }
    }
  } cleanup{directory};
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    ASSERT_TRUE(stream.good());
    nlohmann::json graph;
    stream >> graph;
    ASSERT_NO_FATAL_FAILURE(check_graph(graph));
  };

  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model_data, "NonZero_CPU", helper.feeds_, expected));
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model_data, "NonZero_QNN", options, ExpectedEPNodeAssignment::All,
                                         helper.feeds_, actual,
                                         ORT_LOGGING_LEVEL_ERROR, {}, std::nullopt,
                                         check_graph ? &checker : nullptr));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  ASSERT_EQ(expected.size(), output_count);
  ASSERT_EQ(actual.size(), output_count);
  const auto expected_info = expected[0].GetTensorTypeAndShapeInfo();
  const auto actual_info = actual[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(expected_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  ASSERT_EQ(actual_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  const auto exp_shape = expected_info.GetShape();
  const auto act_shape = actual_info.GetShape();
  const auto rank = static_cast<int64_t>(spec.input_shape.size());
  ASSERT_EQ(exp_shape, (std::vector<int64_t>{rank, spec.nonzero_count}));
  ASSERT_EQ(act_shape, (std::vector<int64_t>{rank, ComputeNonZeroOutputCapacity(spec)}));
  const auto* exp_data = expected[0].GetTensorData<int64_t>();
  const auto* act_data = actual[0].GetTensorData<int64_t>();
  for (int64_t row = 0; row < rank; ++row) {
    for (int64_t col = 0; col < spec.nonzero_count; ++col) {
      EXPECT_EQ(exp_data[row * exp_shape[1] + col], act_data[row * act_shape[1] + col])
          << "Index mismatch at [" << row << ", " << col << "]";
    }
    // Enhancement: the legacy all-zero comparison executes no value checks.
    for (int64_t col = spec.nonzero_count; col < act_shape[1]; ++col) {
      EXPECT_EQ(act_data[row * act_shape[1] + col], int64_t{-1})
          << "NonZero padding must be -1 at [" << row << ", " << col << "]";
    }
  }
}

}  // namespace

class QnnAcc_NonZero_AccuracyTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<NonZeroSpec> {};

TEST_P(QnnAcc_NonZero_AccuracyTest, Case) {
  const auto& spec = GetParam();
  std::vector<Ort::Value> expected, actual;
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  RunNonZeroAccuracy(spec, BuildNonZeroModel(spec), check, expected, actual);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_NonZero_AccuracyTest, ::testing::ValuesIn(GetNonZeroParitySpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

class QnnAcc_NonZero_Accuracy_EnhancementTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_NonZero_Accuracy_EnhancementTest, NonZero_NegativeAndSignedZero) {
  const auto& spec = GetNonZeroSignedZeroSpec();
  std::vector<Ort::Value> expected, actual;
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  ASSERT_NO_FATAL_FAILURE(RunNonZeroAccuracy(spec, BuildNonZeroModel(spec), check, expected, actual));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  const auto* indices = actual[0].GetTensorData<int64_t>();
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(indices[1], 2);
  EXPECT_EQ(indices[2], 4);
}

class QnnAcc_NonZero_Accuracy_GatherTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_NonZero_Accuracy_GatherTest, NonZero_Gather_1D_Int32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  std::vector<Ort::Value> expected, actual;
  ASSERT_NO_FATAL_FAILURE(RunNonZeroAccuracy(GetNonZeroGatherSpec(), BuildNonZeroGatherModel,
                                             AssertNonZeroGatherGraph, expected, actual, 3,
                                             /*skip_fp16_on_linux_arm64=*/false));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  const std::vector<std::vector<int32_t>> values{{10, 20, 30, 40, 50}, {100, 200, 300, 400, 500}};
  for (size_t output = 1; output < 3; ++output) {
    const auto expected_info = expected[output].GetTensorTypeAndShapeInfo();
    const auto actual_info = actual[output].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(expected_info.GetShape(), (std::vector<int64_t>{5}));
    ASSERT_EQ(actual_info.GetShape(), expected_info.GetShape());
    ASSERT_EQ(expected_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    ASSERT_EQ(actual_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    const auto* exp_data = expected[output].GetTensorData<int32_t>();
    const auto* act_data = actual[output].GetTensorData<int32_t>();
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(act_data[i], exp_data[i]) << "Gather output " << output << " index " << i;
      EXPECT_EQ(act_data[i], values[output - 1][i]);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build
