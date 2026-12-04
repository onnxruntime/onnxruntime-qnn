// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Session-level snapshot helpers for QNN EP unit tests.
//
// Drives a model through the full ORT InferenceSession (AOT inline,
// EnsureUniqueDQ, L1 transformers, Partition::transform_layout_fn,
// QNN EP Compile -> ComposeQnnGraph -> JSON dump) and diffs the resulting
// QNN graph against a stored golden. Captures what QNN actually receives
// after pre-partition + partition-time transforms — content the op-builder
// snapshot (AssertSnapshotJson, qnn_unit_test_utils.h) cannot see because
// it bypasses ORT optimizer / partition entirely.
//
// Per-op-type role (see evolve_ut_infra_plan.md §Op-builder vs Session
// Snapshot):
//   * Layout-agnostic ops (Clip, Add, Mul, ...): primary is the op-builder
//     snapshot; this layer is a narrow L1-regression sentinel (~1 case / op).
//   * Layout-sensitive ops (Conv, Pool, Resize, Transpose, ...): primary
//     here — only this layer captures the post-transform_layout_fn NHWC
//     graph that QNN backend op validation actually receives.
//
// L2+ regressions (ClipQuantFusion, ReluQuantFusion, ...) are intentionally
// out of scope: JSON dumps inside Partition::Compile before L2 runs. L2
// transformers live in ORT core and are not changed by QNN EP develop PRs;
// L2 regressions are caught by the ORT up-level CI lane (full accuracy).
//
// AssertSessionSnapshotJson expects one partition; AssertSessionSnapshotJsons
// preserves every partition in a sorted JSON array.
//
// Usage:
//
//   ProviderOptions provider_options;
//   provider_options["backend_type"] = "htp";
//   provider_options["offload_graph_io_quantization"] = "0";
//
//   auto build = [](ModelTestBuilder& builder) { /* build QDQ Clip graph */ };
//   AssertSessionSnapshotJson(build, provider_options, /*opset=*/13,
//                             "Clip_U8_DefaultMinMax_Rank4");
//
// Goldens live alongside op-builder-snapshot goldens under the golden root
// (which points directly at the goldens tree):
//   $QNN_UT_SNAPSHOT_GOLDEN_DIR/<subdir>/<basename>.json
// Distinguished from op-builder goldens by the tier directory
// (e.g. session_snapshot/ vs snapshot/) and by the `QnnSnapshot_*`
// test name. Subdir auto-derived from caller __FILE__ via
// DeriveGoldenSubdirFromFile (same as AssertSnapshotJson).
//
// Generate / update goldens with (both env vars on one line):
//   QNN_UT_SNAPSHOT_GOLDEN_DIR=<dir> QNN_UT_SNAPSHOT_GOLDEN_UPDATE=1 ./onnxruntime_provider_test --gtest_filter='QnnSnapshot_*'

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <functional>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/infra/qnn_graph_dump_utils.h"
#include "test/providers/qnn/infra/snapshot_golden_utils.h"

namespace onnxruntime {
namespace test {

namespace detail {
inline void AssertSessionSnapshot(
    const GetTestModelFn& build_test_case,
    ProviderOptions provider_options,
    int opset_version,
    const std::string& golden_basename,
    std::string golden_subdir,
    const char* caller_file,
    QnnSnapshotFormat format,
    const std::function<void(const std::vector<nlohmann::json>&)>& graph_verifier,
    const std::function<void(const Ort::Session&)>& session_verifier) {
  if (golden_subdir.empty()) {
    golden_subdir = DeriveGoldenSubdirFromFile(caller_file);
    ASSERT_FALSE(golden_subdir.empty())
        << "Could not derive session snapshot golden_subdir from " << caller_file
        << "; pass golden_subdir explicitly to override.";
  }

  QnnGraphDumpDirectory directory("qnn_session_snapshot");
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = directory.path().string();
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build_test_case, opset_version);

  // Compile during session initialization; graph snapshots do not invoke Run.
  // Declaration order keeps registration alive through session destruction and
  // keeps the exclusive dump directory alive until all readers finish.
  RegisteredEpDeviceUniquePtr registered_ep_device;
  Ort::SessionOptions session_options;
  session_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  RegisterQnnEpLibrary(registered_ep_device, session_options, "QNNExecutionProvider", provider_options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);
  if (session_verifier) {
    session_verifier(session);
    if (::testing::Test::HasFailure()) return;
  }
  CompareQnnGraphDumps(ReadQnnGraphDumps(directory.path()), golden_basename, golden_subdir,
                       "Session-snapshot", format, graph_verifier);
}
}  // namespace detail

// Trailing verifier follows caller_file to preserve existing caller syntax.
// Like the all-partition variant, it runs after normalization, before golden
// comparison; assertion failure cannot be hidden by a missing golden skip.
inline void AssertSessionSnapshotJson(
    const GetTestModelFn& build_test_case,
    ProviderOptions provider_options,
    int opset_version,
    const std::string& golden_basename,
    std::string golden_subdir = "",
    const char* caller_file = __builtin_FILE(),
    const std::function<void(const nlohmann::json&)>& graph_verifier = {}) {
  detail::AssertSessionSnapshot(build_test_case, std::move(provider_options), opset_version,
                                golden_basename, std::move(golden_subdir), caller_file,
                                QnnSnapshotFormat::SingleGraph,
                                [&](const auto& graphs) { if (graph_verifier) graph_verifier(graphs.front()); }, {});
}

inline void AssertSessionSnapshotJsons(
    const GetTestModelFn& build_test_case,
    ProviderOptions provider_options,
    int opset_version,
    const std::string& golden_basename,
    std::string golden_subdir = "",
    const char* caller_file = __builtin_FILE(),
    const std::function<void(const std::vector<nlohmann::json>&)>& graph_verifier = {},
    const std::function<void(const Ort::Session&)>& session_verifier = {}) {
  detail::AssertSessionSnapshot(build_test_case, std::move(provider_options), opset_version,
                                golden_basename, std::move(golden_subdir), caller_file,
                                QnnSnapshotFormat::PartitionArray, graph_verifier, session_verifier);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
