// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#define QNN_FUSED_MAT_MUL_SESSION_TEST
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_utils.h"
#undef QNN_FUSED_MAT_MUL_SESSION_TEST

namespace onnxruntime::test {
namespace {

void ReadFusedMatMulGraph(const std::filesystem::path& directory, nlohmann::json& graph) {
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto name = entry.path().filename().string();
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        name.rfind("QNNExecutionProvider_", 0) == 0 && name.find("_tensor_log.") == std::string::npos) {
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u) << "Expected one QNN partition in " << directory;
  std::ifstream stream(dumps.front());
  ASSERT_TRUE(stream.good()) << dumps.front();
  stream >> graph;
  ASSERT_TRUE(graph.contains("graph"));
}

template <typename QType>
void RunFusedMatMulQDQAccuracy(const FusedMatMulSpec& spec) {
  auto options = MakeFusedMatMulQDQProviderOptions();
  const auto inputs = MakeFusedMatMulInputs(spec);
  QnnScopedTempDir temp;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json() ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                                                                       : temp.path();
  options["json_qnn_graph_dir"] = directory.string();

  std::vector<QuantParams<QType>> observed_output_params;
  auto qdq = BuildFusedMatMulQDQModel<QType>(spec, inputs);
  GetTestQDQModelFn<QType> observe = [&](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    qdq(builder, params);
    observed_output_params = params;
  };
  std::function<void(const Ort::Session&)> assert_graph = [&](const Ort::Session&) {
    ASSERT_EQ(observed_output_params.size(), 1u);
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(ReadFusedMatMulGraph(directory, graph));
    AssertFusedMatMulQDQGraph(graph, spec, inputs, observed_output_params[0]);
  };
  TestQDQModelAccuracy(BuildFusedMatMulFloatModel(spec, inputs), observe, options, kFusedMatMulOpset,
                       ExpectedEPNodeAssignment::All, QDQTolerance(5e-3f), ORT_LOGGING_LEVEL_ERROR,
                       "", {}, std::nullopt, &assert_graph);
}

}  // namespace

class QnnAcc_FusedMatMul_AccuracyTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<FusedMatMulSpec> {};

TEST_P(QnnAcc_FusedMatMul_AccuracyTest, Case) {
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}, {"enable_htp_fp16_precision", "1"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  QnnScopedTempDir temp;
  const auto directory = QNNTestEnvironment::GetInstance().dump_json() ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                                                                       : temp.path();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const std::function<void(const Ort::Session&)> assert_graph = [&](const Ort::Session&) {
    nlohmann::json graph;
    ASSERT_NO_FATAL_FAILURE(ReadFusedMatMulGraph(directory, graph));
    AssertFusedMatMulGraph(graph, spec);
  };
  RunQnnModelTest(BuildFusedMatMulFloatModel(spec, MakeFusedMatMulInputs(spec)), options, kFusedMatMulOpset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-3f), &assert_graph});
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_FusedMatMul_AccuracyTest, ::testing::ValuesIn(kFusedMatMulFloatSpecs),
    [](const ::testing::TestParamInfo<FusedMatMulSpec>& info) { return info.param.name; });

class QnnAcc_FusedMatMul_Accuracy_QDQTest : public QnnHTPBackendTests,
                                            public ::testing::WithParamInterface<FusedMatMulSpec> {};

TEST_P(QnnAcc_FusedMatMul_Accuracy_QDQTest, Case) {
  const auto& spec = GetParam();
  if (spec.data == FusedMatMulData::QDQU16) {
    RunFusedMatMulQDQAccuracy<uint16_t>(spec);
  } else {
    RunFusedMatMulQDQAccuracy<uint8_t>(spec);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_FusedMatMul_Accuracy_QDQTest, ::testing::ValuesIn(kFusedMatMulQDQSpecs),
    [](const ::testing::TestParamInfo<FusedMatMulSpec>& info) { return info.param.name; });

}  // namespace onnxruntime::test

#endif  // Accuracy and legacy HTP compile guards
