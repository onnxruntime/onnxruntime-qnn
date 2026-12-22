// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT
#include "test/providers/qnn/test_support/builder/opbuilder/groupnormalization/groupnormalization_utils.h"
#undef QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT

namespace onnxruntime::test {
namespace {

GetTestModelFn BuildGroupNormalizationFp32Model(const GroupNormalizationFloatSpec& spec) {
  return [&spec](ModelTestBuilder& builder) {
    MakeTestInput(builder, "X", TestInputDef<float>{spec.shape, false, spec.input});
    const std::vector<int64_t> affine_shape{spec.shape[1]};
    MakeTestInput(builder, "scale", TestInputDef<float>{affine_shape, true, spec.scale});
    MakeTestInput(builder, "bias", TestInputDef<float>{affine_shape, true, spec.bias});
    builder.AddNode("group_norm", "GroupNormalization", {"X", "scale", "bias"}, {"Y"}, "",
                    {builder.MakeScalarAttribute("num_groups", spec.groups),
                     builder.MakeScalarAttribute("epsilon", spec.epsilon)});
    builder.MakeOutput<float>("Y", spec.shape);
  };
}

void SetupGroupNormalizationGraphDump(ProviderOptions& options,
                                      const QnnScopedTempDir& temporary_dir,
                                      std::filesystem::path& graph_dir) {
  graph_dir = temporary_dir.path();
  if (QNNTestEnvironment::GetInstance().dump_json()) {
    // The maintained numerical helpers override the dump directory when this
    // diagnostic is enabled. Match it and remove only this testcase's stale
    // graph dumps, leaving existing model/diagnostic artifacts alone.
    graph_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
    for (const auto& entry : std::filesystem::directory_iterator(graph_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".json" &&
          entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0) {
        ASSERT_TRUE(std::filesystem::remove(entry.path())) << entry.path();
      }
    }
  }
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = graph_dir.string();
}

void ReadGroupNormalizationGraph(const std::filesystem::path& graph_dir, nlohmann::json& root) {
  std::vector<std::filesystem::path> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(graph_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  ASSERT_EQ(graphs.size(), 1u) << graph_dir;
  std::ifstream input(graphs[0]);
  ASSERT_TRUE(input.good()) << graphs[0];
  root = nlohmann::json::parse(input, nullptr, false);
  ASSERT_TRUE(root.contains("graph")) << graphs[0];
}

void RunGroupNormalizationFp32Accuracy(const GroupNormalizationFloatSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  const QnnScopedTempDir temporary_dir;
  std::filesystem::path graph_dir;
  ASSERT_NO_FATAL_FAILURE(SetupGroupNormalizationGraphDump(options, temporary_dir, graph_dir));
  RunQnnModelTest(BuildGroupNormalizationFp32Model(spec), options, kGroupNormalizationOpset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.01f)});
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;

  nlohmann::json root;
  ASSERT_NO_FATAL_FAILURE(ReadGroupNormalizationGraph(graph_dir, root));
  const auto& graph = root.at("graph");
  const nlohmann::json* norm = nullptr;
  ASSERT_NO_FATAL_FAILURE(AssertGroupNormalizationGraph(graph, spec.shape, spec.groups, spec.epsilon, false, norm));
  EXPECT_EQ(graph.at("nodes").size(), 3u);
  AssertGroupNormalizationLayoutEdges(graph, *norm, "X", "Y", spec.shape.size());
  AssertGroupNormalizationFp32Boundaries(graph, spec.shape, "X", "Y");
}

void RunGroupNormalizationQDQU16Accuracy() {
  auto options = MakeGroupNormalizationQDQU16ProviderOptions();
  const QnnScopedTempDir temporary_dir;
  std::filesystem::path graph_dir;
  ASSERT_NO_FATAL_FAILURE(SetupGroupNormalizationGraphDump(options, temporary_dir, graph_dir));
  std::vector<QuantParams<uint16_t>> output_params;
  TestQDQModelAccuracy(BuildGroupNormalizationFp32ReferenceModel(),
                       BuildGroupNormalizationQDQU16Model(&output_params),
                       options, kGroupNormalizationOpset, ExpectedEPNodeAssignment::All);
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;

  nlohmann::json root;
  ASSERT_NO_FATAL_FAILURE(ReadGroupNormalizationGraph(graph_dir, root));
  ASSERT_EQ(output_params.size(), 1u);
  AssertGroupNormalizationQDQU16Graph(root, output_params[0]);
}

}  // namespace

class QnnAcc_GroupNormalization_AccuracyTest : public QnnHTPBackendTests {};
class QnnAcc_GroupNormalization_Accuracy_QDQU16Test : public QnnHTPBackendTests {};

TEST_F(QnnAcc_GroupNormalization_AccuracyTest, GroupNorm_Float_Default) {
  RunGroupNormalizationFp32Accuracy(kGroupNormalizationFloatDefault);
}

TEST_F(QnnAcc_GroupNormalization_AccuracyTest, GroupNorm_Float_MultipleGroups) {
  RunGroupNormalizationFp32Accuracy(kGroupNormalizationFloatMultipleGroups);
}

TEST_F(QnnAcc_GroupNormalization_AccuracyTest, GroupNorm_Float_LargeEpsilon) {
  RunGroupNormalizationFp32Accuracy(kGroupNormalizationFloatLargeEpsilon);
}

TEST_F(QnnAcc_GroupNormalization_AccuracyTest, GroupNorm_Float_3D) {
  RunGroupNormalizationFp32Accuracy(kGroupNormalizationFloat3D);
}

TEST_F(QnnAcc_GroupNormalization_Accuracy_QDQU16Test, GroupNormQdqU16U16) {
  RunGroupNormalizationQDQU16Accuracy();
}

}  // namespace onnxruntime::test

#endif
