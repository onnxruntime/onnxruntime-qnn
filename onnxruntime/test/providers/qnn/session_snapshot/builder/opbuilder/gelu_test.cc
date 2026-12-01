// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "test/providers/qnn/infra/snapshot_golden_utils.h"
#include "test/providers/qnn/qnn_node_group/gelu_scenario_utils.h"

namespace onnxruntime {
namespace test {
using namespace gelu_test;

// Fusion and rejection belong to the node-group/session path. Negative graphs
// can have several partitions; compare all of them, without dropping that case
// or imposing AssertSessionSnapshotJson's single-partition restriction.
class QnnSnapshot_Gelu_SessionTest : public QnnHTPBackendTests,
                                     public ::testing::WithParamInterface<GeluSpec> {};

TEST_P(QnnSnapshot_Gelu_SessionTest, Case) {
  const auto& spec = GetParam();
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  GeluDumpDirectory directory;
  auto options = GeluProviderOptions();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.path().string();
#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, GeluSessionModel(spec), GeluOpset(spec));
  RegisteredEpDeviceUniquePtr device;
  Ort::SessionOptions session_options;
  session_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  RegisterQnnEpLibrary(device, session_options, "QNNExecutionProvider", options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);
  auto graphs = ReadGeluGraphs(directory.path());
  ASSERT_NO_FATAL_FAILURE(AssertGeluFusion(graphs, spec.fused, spec.shape));
  EXPECT_EQ(session.GetOutputCount(), (spec.kind == GeluKind::TanhShared ||
                                       spec.kind == GeluKind::TanhSharedForward)
                                          ? 2u
                                          : 1u);
  for (auto& graph : graphs) NormalizeQnnJSONGraph(graph);
  std::sort(graphs.begin(), graphs.end(), [](const auto& lhs, const auto& rhs) { return lhs.dump() < rhs.dump(); });
  CompareOrWriteGolden(nlohmann::json(graphs).dump(2) + "\n", spec.name,
                       "session_snapshot/builder/opbuilder/gelu", "Gelu session snapshot");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Gelu_SessionTest, ::testing::ValuesIn(GeluSpecs(false)),
    [](const ::testing::TestParamInfo<GeluSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
