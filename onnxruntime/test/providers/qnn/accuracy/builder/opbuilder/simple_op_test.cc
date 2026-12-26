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
#include <fstream>
#include <optional>
#include "test/providers/qnn/test_support/builder/opbuilder/simple/lpnormalization_utils.h"

namespace onnxruntime::test {

namespace {
template <typename QType>
void AssertLpNormalizationAccuracy() {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);

  // Use a fresh case-owned directory. QNN_DUMP_ONNX remains independent.
  const QnnScopedTempDir temporary;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json()
                             ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                             : temporary.path();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();

  const auto qdq = BuildLpNormalizationQDQModel<QType>();
  std::optional<QuantParams<QType>> output;
  GetTestQDQModelFn<QType> build = [&](ModelTestBuilder& model, std::vector<QuantParams<QType>>& params) {
    ASSERT_EQ(params.size(), 1u);
    output = params[0];
    qdq(model, params);
  };
  TestQDQModelAccuracy(BuildLpNormalizationModel(), build, options, kLpNormalizationOpset, ExpectedEPNodeAssignment::All);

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

  ASSERT_TRUE(output.has_value());
  AssertLpNormalizationGraph(graph, *output);
}
}  // namespace

class QnnAcc_SimpleOp_Accuracy_G08Test : public QnnHTPBackendTests {};

TEST_F(QnnAcc_SimpleOp_Accuracy_G08Test, LpNormalizationU8Rank4) {
  AssertLpNormalizationAccuracy<uint8_t>();
}

TEST_F(QnnAcc_SimpleOp_Accuracy_G08Test, LpNormalizationU16Rank4) {
  AssertLpNormalizationAccuracy<uint16_t>();
}

}  // namespace onnxruntime::test

#endif
