// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))
#include <cstring>
#include <filesystem>
#include <fstream>
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/statefulgru_utils.h"
namespace onnxruntime::test {
namespace {
GetTestModelFn BuildGRUFp32ReferenceModel(const StatefulGruSpec& s) {
  return [s](ModelTestBuilder& builder) {
    for (const char* name : {"X", "W", "R"}) MakeTestInput(builder, name, MakeStatefulGruInput(s, name));
    MakeTestInput(builder, "initial_h", TestInputDef<float>({1, s.batch, s.hidden}, false, std::vector<float>(s.batch * s.hidden, 0.0f)));
    builder.MakeOutput<float>("Y", std::vector<int64_t>{s.sequence, 1, s.batch, s.hidden});
    builder.MakeOutput<float>("Y_h", std::vector<int64_t>{1, s.batch, s.hidden});
    builder.AddNode("gru_reference", "GRU", {"X", "W", "R", "", "", "initial_h"}, {"Y", "Y_h"}, "",
                    {builder.MakeStringAttribute("direction", s.direction), builder.MakeScalarAttribute("hidden_size", static_cast<int64_t>(s.hidden)), builder.MakeScalarAttribute("linear_before_reset", s.linear_before_reset)});
  };
}
void GetStatefulGruQnnGraphDump(const std::filesystem::path& directory, nlohmann::json& graph) {
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log.") == std::string::npos) paths.push_back(entry.path());
  }
  ASSERT_EQ(paths.size(), 1u) << directory;
  std::ifstream input(paths[0]);
  ASSERT_TRUE(input.good());
  graph = nlohmann::json::parse(input);
}
void AssertStatefulGruAccuracyGraph(const StatefulGruSpec& s, const ProviderOptions& options) {
  nlohmann::json graph;
  ASSERT_NO_FATAL_FAILURE(GetStatefulGruQnnGraphDump(options.at("json_qnn_graph_dir"), graph));
  if (s.kind == StatefulGruDataKind::Fp32)
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruGraph(graph, s));
  else
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruQDQGraph(graph, s));
}
ProviderOptions MakeStatefulGruAccuracyOptions(const StatefulGruSpec& s) {
  auto options = MakeStatefulGruProviderOptions(s);
  const auto directory = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json") {
      EXPECT_TRUE(std::filesystem::remove(entry.path()));
    }
  }
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  return options;
}
void RunStatefulGruAssignmentAccuracy(const StatefulGruSpec& s) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto options = MakeStatefulGruAccuracyOptions(s);
  auto build = s.kind == StatefulGruDataKind::Fp32 ? BuildStatefulGruFp32Model(s) : s.kind == StatefulGruDataKind::QDQU8 ? BuildStatefulGruQDQU8Model(s)
                                                                                                                         : BuildStatefulGruQDQU16Model(s);
  ModelTestBuilder helper;
  build(helper);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", 21}, {kMSDomain, 1}, {"qti_aisw", 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain);
    import->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model;
  helper.model_.SerializeToString(&model);
  RegisteredEpDeviceUniquePtr device;
  Ort::SessionOptions session_options;
  RegisterQnnEpLibrary(device, session_options, "QNNExecutionProvider", options);
  session_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  ScopedOrtSession scoped(std::move(device), Ort::Session(*GetOrtEnv(), model.data(), model.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruAccuracyGraph(s, options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), "QNNExecutionProvider", ExpectedEPNodeAssignment::All));
  // Assignment-only legacy: no fabricated CPU StatefulGru numerical baseline.
}
void RunStatefulGruResetAccuracy(const StatefulGruSpec& spec, const GetTestModelFn& build_test_case,
                                 const char* log_id,
                                 const ProviderOptions& provider_options,
                                 int opset,
                                 const char* reset_input_name) {
  ModelTestBuilder helper;
  build_test_case(helper);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset}, {kMSDomain, 1}, {kQtiAiswDomain, 1}}) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  std::string model_data;
  helper.model_.SerializeToString(&model_data);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string registration_name = "QNNExecutionProvider";
  Ort::SessionOptions session_options;
  RegisterQnnEpLibrary(registered_ep_device, session_options, registration_name, provider_options);
  session_options.SetLogId(log_id);
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");

  ScopedOrtSession scoped(std::move(registered_ep_device),
                          Ort::Session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruAccuracyGraph(spec, provider_options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), registration_name, ExpectedEPNodeAssignment::All));

  const auto run_and_copy_outputs = [&]() {
    std::vector<Ort::Value> outputs;
    RunWithEP(scoped.session(), Ort::RunOptions{nullptr}, helper.feeds_, outputs);
    std::vector<std::vector<uint8_t>> output_bytes;
    output_bytes.reserve(outputs.size());
    for (const auto& output : outputs) {
      const auto* data = static_cast<const uint8_t*>(output.GetTensorRawData());
      output_bytes.emplace_back(data, data + output.GetTensorSizeInBytes());
    }
    return output_bytes;
  };

  if (reset_input_name == nullptr) {
    const auto first = run_and_copy_outputs();
    const auto state_retained = run_and_copy_outputs();
    EXPECT_NE(first, state_retained) << "An omitted BlockOp reset defaults to false and must retain state.";
    return;
  }

  auto reset_it = helper.feeds_.find(reset_input_name);
  ASSERT_NE(reset_it, helper.feeds_.end()) << "Missing reset input: " << reset_input_name;
  ASSERT_EQ(reset_it->second.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
  ASSERT_EQ(reset_it->second.GetTypeInfo().GetTensorTypeAndShapeInfo().GetShape().size(), 0U);
  bool* reset = reset_it->second.GetTensorMutableData<bool>();

  *reset = true;
  const auto reset_first = run_and_copy_outputs();
  *reset = false;
  const auto state_retained = run_and_copy_outputs();
  *reset = true;
  const auto reset_again = run_and_copy_outputs();

  EXPECT_EQ(reset_first, reset_again) << "reset=true must restore the initial state in the same session.";
  EXPECT_NE(reset_first, state_retained) << "reset=false must retain state from the preceding run.";
}
void RunStatefulGruNumericsAccuracy(const StatefulGruSpec& spec, const GetTestModelFn& build_stateful_case,
                                    const GetTestModelFn& build_reference_case,
                                    const char* log_id,
                                    const ProviderOptions& provider_options,
                                    int opset,
                                    const char* reset_input_name,
                                    const std::vector<std::string>& reference_state_input_names,
                                    float abs_tolerance) {
  const auto serialize_model = [opset](const GetTestModelFn& build_test_case, ModelTestBuilder& helper) {
    build_test_case(helper);
    const std::unordered_map<std::string, int> domain_to_version = {
        {"", opset}, {kMSDomain, 1}, {kQtiAiswDomain, 1}};
    for (const auto& [domain, version] : domain_to_version) {
      const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{helper.model_.add_opset_import()};
      opset_id_proto->set_domain(domain);
      opset_id_proto->set_version(version);
    }
    helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

    std::string model_data;
    helper.model_.SerializeToString(&model_data);
    return model_data;
  };

  ModelTestBuilder stateful_helper;
  const std::string stateful_model_data = serialize_model(build_stateful_case, stateful_helper);
  ModelTestBuilder reference_helper;
  const std::string reference_model_data = serialize_model(build_reference_case, reference_helper);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string registration_name = "QNNExecutionProvider";
  Ort::SessionOptions qnn_session_options;
  RegisterQnnEpLibrary(registered_ep_device, qnn_session_options, registration_name, provider_options);
  qnn_session_options.SetLogId(log_id);
  qnn_session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  ScopedOrtSession scoped_qnn_session(
      std::move(registered_ep_device),
      Ort::Session(*GetOrtEnv(), stateful_model_data.data(), stateful_model_data.size(), qnn_session_options));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruAccuracyGraph(spec, provider_options));
  ASSERT_NO_FATAL_FAILURE(
      VerifyEPNodeAssignment(scoped_qnn_session.session(), registration_name, ExpectedEPNodeAssignment::All));

  Ort::SessionOptions cpu_session_options;
  Ort::Session cpu_session(*GetOrtEnv(), reference_model_data.data(), reference_model_data.size(), cpu_session_options);

  const auto reset_it = stateful_helper.feeds_.find(reset_input_name);
  ASSERT_NE(reset_it, stateful_helper.feeds_.end()) << "Missing reset input: " << reset_input_name;
  ASSERT_EQ(reset_it->second.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
  bool* reset = reset_it->second.GetTensorMutableData<bool>();

  const auto run_and_compare = [&](const char* run_name) -> std::vector<Ort::Value> {
    std::vector<Ort::Value> qnn_outputs;
    RunWithEP(scoped_qnn_session.session(), Ort::RunOptions{nullptr}, stateful_helper.feeds_, qnn_outputs);

    std::vector<Ort::Value> reference_outputs;
    RunWithEP(cpu_session, Ort::RunOptions{nullptr}, reference_helper.feeds_, reference_outputs);
    if (qnn_outputs.size() != reference_outputs.size()) {
      ADD_FAILURE() << "QNN and CPU produced a different number of outputs.";
      return std::vector<Ort::Value>{};
    }
    const std::vector<std::string> output_names = scoped_qnn_session.session().GetOutputNames();
    if (qnn_outputs.size() != output_names.size()) {
      ADD_FAILURE() << "QNN output names do not match QNN outputs.";
      return std::vector<Ort::Value>{};
    }
    for (size_t i = 0; i < qnn_outputs.size(); ++i) {
      VerifyOutput(std::string(run_name) + "/" + output_names[i], reference_outputs[i], qnn_outputs[i],
                   ElementwiseAbsoluteVerifier(abs_tolerance));
    }
    return qnn_outputs;
  };

  *reset = true;
  const std::vector<Ort::Value> first_qnn_outputs = run_and_compare("reset=true");
  ASSERT_EQ(first_qnn_outputs.size(), reference_state_input_names.size() + 1);
  for (size_t i = 0; i < reference_state_input_names.size(); ++i) {
    auto reference_state_it = reference_helper.feeds_.find(reference_state_input_names[i]);
    ASSERT_NE(reference_state_it, reference_helper.feeds_.end())
        << "Missing reference state input: " << reference_state_input_names[i];
    const Ort::Value& qnn_state = first_qnn_outputs[i + 1];
    Ort::Value& reference_state = reference_state_it->second;
    ASSERT_EQ(qnn_state.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(),
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(reference_state.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(),
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(qnn_state.GetTensorSizeInBytes(), reference_state.GetTensorSizeInBytes());
    std::memcpy(reference_state.GetTensorMutableData<float>(), qnn_state.GetTensorData<float>(),
                qnn_state.GetTensorSizeInBytes());
  }

  *reset = false;
  run_and_compare("reset=false");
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
  const auto options = MakeStatefulGruAccuracyOptions(spec);
  RunStatefulGruResetAccuracy(spec, BuildStatefulGruFp32Model(spec), "StatefulGRU_ResetBehavior", options, 21, "sgru_reset");
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_matches_standard_gru_across_inferences) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = kStatefulGruParitySpecs[14];
  const auto options = MakeStatefulGruAccuracyOptions(spec);
  RunStatefulGruNumericsAccuracy(spec, BuildStatefulGruFp32Model(spec), BuildGRUFp32ReferenceModel(spec), "StatefulGRU_Numerics", options, 21, "sgru_reset", {"initial_h"}, 1e-2f);
}
TEST_F(QnnAcc_StatefulGru_AccuracyTest, StatefulGRU_Fp32_omitted_reset_retains_state) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulGru requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = kStatefulGruParitySpecs[15];
  const auto options = MakeStatefulGruAccuracyOptions(spec);
  RunStatefulGruResetAccuracy(spec, BuildStatefulGruFp32Model(spec), "StatefulGRU_ResetBehavior", options, 21, nullptr);
}
}  // namespace onnxruntime::test
#endif
