// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

namespace onnxruntime {
namespace test {

#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
class QnnAcc_SimpleOp_Accuracy_SumTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<SimpleSumSpec> {};

TEST_P(QnnAcc_SimpleOp_Accuracy_SumTest, Case) {
  const auto& spec = GetParam();
  const auto options = SimpleSumProviderOptions();
  if (spec.uint16) {
    TestQDQModelAccuracy(BuildSimpleSumF32(spec), BuildSimpleSumQDQ<uint16_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  } else {
    TestQDQModelAccuracy(BuildSimpleSumF32(spec), BuildSimpleSumQDQ<uint8_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_SimpleOp_Accuracy_SumTest, ::testing::ValuesIn(kSimpleSumSpecs),
    [](const ::testing::TestParamInfo<SimpleSumSpec>& i) { return std::string(i.param.name); });
#endif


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
      const auto expected = GetLeakyReluOutputQparams(spec);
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

}  // namespace test
}  // namespace onnxruntime

#endif
