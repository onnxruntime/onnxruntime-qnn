// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/stateful_gru_utils.h"

namespace onnxruntime::test {
namespace {

GetTestModelFn BuildStatefulGruCpuReferenceModel(const StatefulGruSpec& s) {
  // The independent standard GRU oracle takes the hidden state as a mutable input.
  if (std::string_view(s.direction) != "forward" || s.bias || !s.y || !s.yh || s.initial_h || !s.reset ||
      !s.literal || s.kind != StatefulGruDataKind::Fp32) {
    throw std::invalid_argument("StatefulGru CPU reference requires the forward FP32 state-feedback scenario");
  }
  return [s](ModelTestBuilder& builder) {
    for (const char* name : {"X", "W", "R"}) {
      MakeTestInput(builder, name, MakeStatefulGruInput(s, name));
    }
    MakeTestInput(builder, "initial_h",
                  TestInputDef<float>({1, s.batch, s.hidden}, false, std::vector<float>(s.batch * s.hidden, 0.0f)));
    builder.MakeOutput<float>("Y", std::vector<int64_t>{s.sequence, 1, s.batch, s.hidden});
    builder.MakeOutput<float>("Y_h", std::vector<int64_t>{1, s.batch, s.hidden});
    builder.AddNode("gru_reference", "GRU", {"X", "W", "R", "", "", "initial_h"}, {"Y", "Y_h"}, "",
                    {builder.MakeStringAttribute("direction", s.direction),
                     builder.MakeScalarAttribute("hidden_size", static_cast<int64_t>(s.hidden)),
                     builder.MakeScalarAttribute("linear_before_reset", s.linear_before_reset)});
  };
}

ProviderOptions MakeStatefulGruAccuracyOptions(const StatefulGruSpec& spec, const QnnScopedTempDir& dump_dir) {
  ProviderOptions options{{"backend_type", "htp"},
                          {"dump_json_qnn_graph", "1"},
                          {"json_qnn_graph_dir", dump_dir.path().string()}};
  if (spec.kind != StatefulGruDataKind::Fp32) {
    options["offload_graph_io_quantization"] = "0";
  }
  return options;
}

void AssertStatefulGruAccuracyGraph(const StatefulGruSpec& spec, const std::filesystem::path& directory) {
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      paths.push_back(entry.path());
    }
  }
  ASSERT_EQ(paths.size(), 1u) << directory;
  std::ifstream input(paths.front());
  ASSERT_TRUE(input.good()) << paths.front();

  const auto graph = nlohmann::json::parse(input);
  if (spec.kind == StatefulGruDataKind::Fp32) {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruGraph(graph, spec));
  } else {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruQDQGraph(graph, spec));
  }
}

void RunStatefulGruAssignmentAccuracy(const StatefulGruSpec& spec) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);

  const QnnScopedTempDir dump_dir;
  const auto options = MakeStatefulGruAccuracyOptions(spec, dump_dir);

  ModelTestBuilder model;
  BuildStatefulGruModel(spec)(model);
  CompleteStatefulGruModel(model, 21);
  std::string model_data;
  ASSERT_TRUE(model.model_.SerializeToString(&model_data));
  ASSERT_NO_FATAL_FAILURE(
      VerifyQnnEpModelAssignment(model_data, "StatefulGRU_QNN", options, ExpectedEPNodeAssignment::All));
  AssertStatefulGruAccuracyGraph(spec, dump_dir.path());
}

}  // namespace

class QnnAcc_StatefulGru_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_sanity_forward) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[0]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_sanity_forward_wo_B) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[1]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_forward_Y_only) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[2]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_QDQ_u8_fallback_forward_lbr0) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[3]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_QDQ_u8_fallback_forward_lbr0_with_reset) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[4]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_QDQ_u8_native_forward_lbr1) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[5]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_QDQ_u16_sanity_forward) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[6]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_QDQ_u8_missing_Y_h_fallback) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[7]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_bidirectional) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[8]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_bidirectional_Y_h_only) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[9]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_with_reset) {
  RunStatefulGruAssignmentAccuracy(kStatefulGruParitySpecs[12]);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_reset_restores_initial_state) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = kStatefulGruParitySpecs[13];
  const QnnScopedTempDir dump_dir;
  const auto options = MakeStatefulGruAccuracyOptions(spec, dump_dir);
  ASSERT_NO_FATAL_FAILURE(VerifyQnnStatefulResetBehavior(
      BuildStatefulGruFp32Model(spec), "StatefulGRU_ResetBehavior", options, 21, "sgru_reset"));
  AssertStatefulGruAccuracyGraph(spec, dump_dir.path());
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_matches_standard_gru_across_inferences) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = kStatefulGruParitySpecs[14];
  const QnnScopedTempDir dump_dir;
  const auto options = MakeStatefulGruAccuracyOptions(spec, dump_dir);
  ASSERT_NO_FATAL_FAILURE(VerifyQnnStatefulRnnNumerics(
      BuildStatefulGruFp32Model(spec), BuildStatefulGruCpuReferenceModel(spec),
      "StatefulGRU_Numerics", options, 21, "sgru_reset", {"initial_h"}, 1e-2f));
  AssertStatefulGruAccuracyGraph(spec, dump_dir.path());
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_omitted_reset_retains_state) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = kStatefulGruParitySpecs[15];
  const QnnScopedTempDir dump_dir;
  const auto options = MakeStatefulGruAccuracyOptions(spec, dump_dir);
  ASSERT_NO_FATAL_FAILURE(VerifyQnnStatefulResetBehavior(
      BuildStatefulGruFp32Model(spec), "StatefulGRU_OmittedResetBehavior", options, 21, nullptr));
  AssertStatefulGruAccuracyGraph(spec, dump_dir.path());
}
}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
