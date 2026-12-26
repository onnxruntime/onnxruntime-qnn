// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <fstream>
#include <optional>
#include "test/providers/qnn/test_support/builder/opbuilder/scatterelements/scatterelements_utils.h"

namespace onnxruntime::test {

namespace {
void AssertScatterElementsAccuracy(const ScatterElementsSpec& spec) {
  auto options = MakeScatterElementsOptions(spec);
  const bool quantized = spec.type == ScatterElementsType::U8;
  if (quantized) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }

  // Use a fresh case-owned directory. QNN_DUMP_ONNX remains independent.
  const QnnScopedTempDir temporary;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temporary.path();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();

  std::optional<QuantParams<uint8_t>> output;
  if (quantized) {
    const auto qdq = BuildScatterElementsQDQModel(spec);
    GetTestQDQModelFn<uint8_t> build = [&](ModelTestBuilder& model, std::vector<QuantParams<uint8_t>>& params) {
      ASSERT_EQ(params.size(), 1u);
      output = params[0];
      qdq(model, params);
    };
    TestQDQModelAccuracy(BuildScatterElementsModel(spec), build, options, spec.opset, ExpectedEPNodeAssignment::All);

  } else {
    RunQnnModelTest(BuildScatterElementsModel(spec), options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)});
  }

  if (::testing::Test::HasFailure()) return;
  std::vector<std::filesystem::path> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  ASSERT_EQ(graphs.size(), 1u) << directory;
  std::ifstream stream(graphs.front());
  ASSERT_TRUE(stream.good()) << graphs.front();
  const auto graph = nlohmann::json::parse(stream);

  if (quantized) {
    ASSERT_TRUE(output.has_value());
  }
  AssertScatterElementsGraph(graph, spec, output ? &*output : nullptr);
}
}  // namespace

class QnnAcc_ScatterElements_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_ScatterElements_AccuracyTest, FloatDynamicNone) {
  AssertScatterElementsAccuracy(kScatterElementsSpecs[0]);
}

TEST_F(QnnAcc_ScatterElements_AccuracyTest, Int32DynamicNone) {
  AssertScatterElementsAccuracy(kScatterElementsSpecs[1]);
}

TEST_F(QnnAcc_ScatterElements_AccuracyTest, U8DynamicNone) {
  AssertScatterElementsAccuracy(kScatterElementsSpecs[2]);
}

TEST_F(QnnAcc_ScatterElements_AccuracyTest, U8DynamicAdd) {
  AssertScatterElementsAccuracy(kScatterElementsSpecs[3]);
}

TEST_F(QnnAcc_ScatterElements_AccuracyTest, U8DynamicMax) {
  AssertScatterElementsAccuracy(kScatterElementsSpecs[4]);
}

TEST_F(QnnAcc_ScatterElements_AccuracyTest, U8DynamicMul) {
  AssertScatterElementsAccuracy(kScatterElementsSpecs[5]);
}

}  // namespace onnxruntime::test

#endif
