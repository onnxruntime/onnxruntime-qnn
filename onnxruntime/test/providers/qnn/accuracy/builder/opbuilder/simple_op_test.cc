// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <string>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

namespace onnxruntime {
namespace test {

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

}  // namespace test
}  // namespace onnxruntime
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <functional>

#include "gtest/gtest.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/atan_asin_sin_cos_utils.h"

namespace onnxruntime::test {
namespace {

template <typename QuantType>
void RunUnaryQDQAccuracy(const std::string& onnx_op, const char* qnn_op, int opset, const TestInputDef<float>& input) {
  QnnScopedTempDir dump;
  auto graph_dir = dump.path();
  if (QNNTestEnvironment::GetInstance().dump_json()) {
    // Match the diagnostic override used by TestQDQModelAccuracy; do not
    // consume stale graphs left in its persistent per-case directory.
    graph_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
    for (const auto& entry : std::filesystem::directory_iterator(graph_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".json" &&
          entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0) {
        ASSERT_TRUE(std::filesystem::remove(entry.path())) << entry.path();
      }
    }
  }
  ProviderOptions options{{"backend_type", "htp"},
                          {"offload_graph_io_quantization", "0"},
                          {"dump_json_qnn_graph", "1"},
                          {"json_qnn_graph_dir", graph_dir.string()}};
  QuantParams<QuantType> output_params{};
  const auto input_params = GetTestInputQuantParams<QuantType>(input);
  std::function<void(const Ort::Session&)> assert_graph = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(ReadUnaryQDQGraph(graph_dir, qnn_op, graph));
    ASSERT_NO_FATAL_FAILURE(AssertUnaryQDQGraph(graph, qnn_op, input_params, output_params));
  };
  TestQDQModelAccuracy(BuildUnaryFp32Model(onnx_op, input), BuildUnaryQDQModel(onnx_op, input, output_params),
                       options, opset, ExpectedEPNodeAssignment::All, QDQTolerance(), ORT_LOGGING_LEVEL_ERROR,
                       "", {}, std::nullopt, &assert_graph);
}

}  // namespace

class QnnAcc_SimpleOp_Accuracy_G06Test : public QnnHTPBackendTests {};

TEST_F(QnnAcc_SimpleOp_Accuracy_G06Test, AtanQDQU8) {
  RunUnaryQDQAccuracy<uint8_t>("Atan", QNN_OP_ELEMENT_WISE_ATAN, kAtanOpset, MakeAtanInput());
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G06Test, AtanQDQU16) {
  RunUnaryQDQAccuracy<uint16_t>("Atan", QNN_OP_ELEMENT_WISE_ATAN, kAtanOpset, MakeAtanInput());
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G06Test, AsinQDQU8) {
  RunUnaryQDQAccuracy<uint8_t>("Asin", QNN_OP_ELEMENT_WISE_ASIN, kAsinOpset, MakeAsinInput());
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G06Test, SinQDQU8) {
  RunUnaryQDQAccuracy<uint8_t>("Sin", QNN_OP_ELEMENT_WISE_SIN, kSinOpset, MakeSinInput());
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G06Test, CosQDQU8) {
  RunUnaryQDQAccuracy<uint8_t>("Cos", QNN_OP_ELEMENT_WISE_COS, kCosOpset, MakeCosInput(false));
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G06Test, CosQDQU8InaccurateFixed) {
  RunUnaryQDQAccuracy<uint8_t>("Cos", QNN_OP_ELEMENT_WISE_COS, kCosOpset, MakeCosInput(true));
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
