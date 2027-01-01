// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <algorithm>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/concat/concat_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {
namespace {

GetTestModelFn BuildConcatFp32Model(const ConcatSpec& spec) {
  return BuildOpTestCase<float>("Concat_node", "Concat", MakeConcatInputs(spec), {},
                                {test::MakeAttribute("axis", spec.axis)});
}

GetTestQDQModelFn<uint8_t> BuildConcatQDQModel(const ConcatSpec& spec) {
  return BuildQDQOpTestCase<uint8_t>("Concat_node", "Concat", MakeConcatInputs(spec), {},
                                     {test::MakeAttribute("axis", spec.axis)});
}

void AssertConcatInputData(const ModelTestBuilder& builder, const ConcatSpec& spec, const char* feed_prefix,
                           const std::vector<std::vector<float>>& expected) {
  ASSERT_EQ(expected.size(), spec.inputs.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    const std::string name = feed_prefix + std::to_string(i);
    const auto& input = spec.inputs[i];
    SCOPED_TRACE(name);
    const auto feed = builder.feeds_.find(name);
    if (input.initializer) {
      EXPECT_EQ(feed, builder.feeds_.end());
      const auto& constants = builder.graph_->initializer();
      const auto initializer = std::find_if(constants.begin(), constants.end(), [&](const auto& tensor) {
        return tensor.name() == name;
      });
      ASSERT_NE(initializer, constants.end());
      EXPECT_EQ((std::vector<int64_t>{initializer->dims().begin(), initializer->dims().end()}), input.shape);
      continue;
    }
    ASSERT_NE(feed, builder.feeds_.end());
    const auto shape = feed->second.GetTensorTypeAndShapeInfo();
    EXPECT_EQ(shape.GetShape(), input.shape);
    ASSERT_EQ(shape.GetElementCount(), expected[i].size());
    if (!expected[i].empty()) {
      EXPECT_TRUE(std::equal(expected[i].begin(), expected[i].end(), feed->second.GetTensorData<float>()));
    }
  }
}

void RunConcatFp32Accuracy(const ConcatSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  // RunQnnModelTest applies this same gate even to an FP32 HTP model.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_concat_accuracy_", diagnostics));
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertCurrentGraph([&](const nlohmann::json& graph) { AssertConcatGraph(graph, spec, true); });
  };
  const auto expected = MakeConcatInputData(spec);
  auto build = [&, build_model = BuildConcatFp32Model(spec)](ModelTestBuilder& builder) {
    build_model(builder);
    AssertConcatInputData(builder, spec, "input_defs_1_", expected);
  };
  RunQnnModelTest(build, options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f), &checker});
}

void RunConcatQDQU8Accuracy(const ConcatSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_concat_accuracy_", diagnostics));
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertCurrentGraph([&](const nlohmann::json& graph) { AssertConcatGraph(graph, spec, true); });
  };
  const auto expected = MakeConcatInputData(spec);
  const auto expected_output = ComputeConcatOutputQuantParams(expected);
  const GetTestModelFn fp32 = [&, build = BuildConcatFp32Model(spec)](ModelTestBuilder& builder) {
    build(builder);
    AssertConcatInputData(builder, spec, "input_defs_1_", expected);
  };
  const GetTestQDQModelFn<uint8_t> qdq = [&, build = BuildConcatQDQModel(spec)](
                                             ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& qparams) {
    ASSERT_EQ(qparams.size(), 1u);
    EXPECT_FLOAT_EQ(qparams.front().scale, expected_output.scale);
    EXPECT_EQ(qparams.front().zero_point, expected_output.zero_point);
    build(builder, qparams);
    AssertConcatInputData(builder, spec, "quant_input_defs_", expected);
  };
  TestQDQModelAccuracy(fp32, qdq, options, spec.opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance{}, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

}  // namespace

class QnnAcc_Concat_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Concat_AccuracyTest, EmptyDynamicFp32) {
  RunConcatFp32Accuracy(kConcatEmptyDynamicFp32);
}

TEST_F(QnnAcc_Concat_AccuracyTest, EmptyInitializerFp32) {
  RunConcatFp32Accuracy(kConcatEmptyInitializerFp32);
}

TEST_F(QnnAcc_Concat_AccuracyTest, QDQU8ThreeInputsLastAxis) {
  RunConcatQDQU8Accuracy(kConcatQDQU8ThreeInputsLastAxis);
}

TEST_F(QnnAcc_Concat_AccuracyTest, QDQU8TwoInputsSecondAxis) {
  RunConcatQDQU8Accuracy(kConcatQDQU8TwoInputsSecondAxis);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
