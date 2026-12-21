// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/statefulgru_utils.h"
namespace onnxruntime::test {
namespace {
// Session-only adapter: generic snapshot imports ONNX/MS, so append the block domain here.
GetTestModelFn BuildStatefulGruSessionModel(const StatefulGruSpec& spec) {
  auto model = spec.kind == StatefulGruDataKind::QDQU8 ? BuildStatefulGruQDQU8Model(spec) : BuildStatefulGruQDQU16Model(spec);
  return [model](ModelTestBuilder& builder) {
    model(builder);
    auto* domain = builder.model_.add_opset_import();
    domain->set_domain("qti_aisw");
    domain->set_version(1);
  };
}
void RunStatefulGruSessionSnapshot(
    const GetTestModelFn& build_test_case,
    ProviderOptions provider_options,
    int opset_version,
    const std::string& golden_basename,
    std::string golden_subdir = "",
    const std::function<void(const nlohmann::json&)>& check_graph = {},
    const char* caller_file = __builtin_FILE()) {
  if (golden_subdir.empty()) {
    golden_subdir = DeriveGoldenSubdirFromFile(caller_file);
    ASSERT_FALSE(golden_subdir.empty()) << caller_file;
  }
  const auto directory = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json") {
      ASSERT_TRUE(std::filesystem::remove(entry.path()));
    }
  }
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = directory.string();

  ModelTestBuilder helper;
  build_test_case(helper);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset_version}, {kMSDomain, 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain);
    import->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  helper.model_.SerializeToString(&model_data);

  RegisteredEpDeviceUniquePtr device;
  Ort::SessionOptions options;
  options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisterQnnEpLibrary(device, options, "QNNExecutionProvider", provider_options);
  ScopedOrtSession scoped(std::move(device), Ort::Session(*GetOrtEnv(), model_data.data(), model_data.size(), options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), "QNNExecutionProvider", ExpectedEPNodeAssignment::All));

  std::vector<std::filesystem::path> jsons;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      jsons.push_back(entry.path());
    }
  }
  ASSERT_EQ(jsons.size(), 1u) << directory;
  std::ifstream input(jsons[0]);
  ASSERT_TRUE(input.good());
  auto graph = nlohmann::json::parse(input);
  if (check_graph) {
    ASSERT_NO_FATAL_FAILURE(check_graph(graph));
    if (::testing::Test::HasFailure()) return;
  }
  NormalizeQnnJSONGraph(graph);
  CompareOrWriteGolden(graph.dump(2) + "\n", golden_basename, golden_subdir, "Session-snapshot");
}
void RunStatefulGruQDQU8Snapshot(const StatefulGruSpec& s) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_EQ(s.kind, StatefulGruDataKind::QDQU8);
  auto check = [s](const nlohmann::json& graph) { ASSERT_NO_FATAL_FAILURE(AssertStatefulGruQDQGraph(graph, s)); };
  RunStatefulGruSessionSnapshot(BuildStatefulGruSessionModel(s), MakeStatefulGruProviderOptions(s), 21, s.name, "", check, __FILE__);
}
void RunStatefulGruQDQU16Snapshot(const StatefulGruSpec& s) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ASSERT_EQ(s.kind, StatefulGruDataKind::QDQU16);
  auto check = [s](const nlohmann::json& graph) { ASSERT_NO_FATAL_FAILURE(AssertStatefulGruQDQGraph(graph, s)); };
  RunStatefulGruSessionSnapshot(BuildStatefulGruSessionModel(s), MakeStatefulGruProviderOptions(s), 21, s.name, "", check, __FILE__);
}
}  // namespace
class QnnSnapshot_StatefulGru_SessionTest : public QnnHTPBackendTests {};
TEST_F(QnnSnapshot_StatefulGru_SessionTest, StatefulGRU_QDQ_u8_fallback_forward_lbr0) { RunStatefulGruQDQU8Snapshot(kStatefulGruParitySpecs[3]); }
TEST_F(QnnSnapshot_StatefulGru_SessionTest, StatefulGRU_QDQ_u8_fallback_forward_lbr0_with_reset) { RunStatefulGruQDQU8Snapshot(kStatefulGruParitySpecs[4]); }
TEST_F(QnnSnapshot_StatefulGru_SessionTest, StatefulGRU_QDQ_u8_native_forward_lbr1) { RunStatefulGruQDQU8Snapshot(kStatefulGruParitySpecs[5]); }
TEST_F(QnnSnapshot_StatefulGru_SessionTest, StatefulGRU_QDQ_u16_sanity_forward) { RunStatefulGruQDQU16Snapshot(kStatefulGruParitySpecs[6]); }
TEST_F(QnnSnapshot_StatefulGru_SessionTest, StatefulGRU_QDQ_u8_missing_Y_h_fallback) { RunStatefulGruQDQU8Snapshot(kStatefulGruParitySpecs[7]); }
}  // namespace onnxruntime::test
#endif
