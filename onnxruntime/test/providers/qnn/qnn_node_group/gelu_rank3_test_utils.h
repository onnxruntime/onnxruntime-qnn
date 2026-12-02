// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once
#include <filesystem>
#include <fstream>
#include "nlohmann/json.hpp"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/infra/gelu_graph_assertions.h"
#include "test/providers/qnn/infra/qnn_graph_dump_utils.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/snapshot_golden_utils.h"
#endif
namespace onnxruntime {
namespace test {
namespace gelu_test {
inline ProviderOptions MakeHtpIrDumpProviderOptions(const std::filesystem::path& dump_dir) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["skip_backend_op_validation"] = "1";
  provider_options["dump_qnn_ir_dlc"] = "1";
  provider_options["dump_qnn_ir_dlc_dir"] = dump_dir.string();
#if defined(_WIN32)
  provider_options["qnn_ir_backend_path"] = "QnnIr.dll";
#else
  provider_options["qnn_ir_backend_path"] = "libQnnIr.so";
#endif
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = dump_dir.string();
  return provider_options;
}

inline void AssertGeluTensorShapeInQnnGraph(const std::filesystem::path& dump_dir,
                                            const std::vector<uint32_t>& expected_shape) {
  AssertGeluFusion(ReadQnnGraphDumps(dump_dir), true,
                   std::vector<int64_t>(expected_shape.begin(), expected_shape.end()));
}

// Match the slow post-layout form of SegFormer-Base's MLP GELUs: channels-first rank-3 GELU,
// followed by a sole [0, 2, 1] transpose and MatMul. Verify the HTP lowering with the IR backend.
inline void RunRank3GeluWithTransposeConsumerIsFlattened(bool snapshot = false) {
  QnnGraphDumpDirectory directory("qnn_gelu_ir");
  const auto& dump_dir = directory.path();

  const ProviderOptions provider_options = MakeHtpIrDumpProviderOptions(dump_dir);

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(
      model, [](ModelTestBuilder& builder) {
        builder.MakeInput<float>("input", {1, 128, 16384}, GetFloatDataInRange(-1.0f, 1.0f, 128 * 16384));
        builder.MakeInitializer<float>("dense_weight", {128, 32}, GetFloatDataInRange(-0.1f, 0.1f, 128 * 32));

        const auto perm = builder.MakeIntsAttribute("perm", {0, 2, 1});
        builder.AddNode("gelu", "Gelu", {"input"}, {"gelu_channels_first"});
        builder.AddNode("transpose_out", "Transpose", {"gelu_channels_first"}, {"gelu_out"}, kOnnxDomain, {perm});
        builder.AddNode("dense", "MatMul", {"gelu_out", "dense_weight"}, {"output"});
        builder.MakeOutput<float>("output", std::vector<int64_t>{1, 16384, 32});
      },
      21);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  RegisterQnnEpLibrary(registered_ep_device, session_options, "QNNExecutionProvider", provider_options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);

  EXPECT_EQ(session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
            (std::vector<int64_t>{1, 16384, 32}));
  AssertGeluTensorShapeInQnnGraph(dump_dir, {16384, 128});
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  if (snapshot) {
    CompareQnnGraphDumps(ReadQnnGraphDumps(dump_dir), "Rank3GeluWithTransposeConsumerIsFlattened",
                         "session_snapshot/builder/opbuilder/gelu", "Gelu IR session snapshot");
  }
#else
  (void)snapshot;
#endif
}

// A rank-3 GELU with a non-Transpose consumer does not exhibit the slow post-layout pattern.
// Keep its original rank instead of applying the targeted SegFormer workaround.
inline void RunRank3GeluWithoutTransposeConsumerIsNotFlattened(bool snapshot = false) {
  QnnGraphDumpDirectory directory("qnn_gelu_ir");
  const auto& dump_dir = directory.path();

  const ProviderOptions provider_options = MakeHtpIrDumpProviderOptions(dump_dir);

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(
      model, [](ModelTestBuilder& builder) {
        builder.MakeInput<float>("input", {1, 2, 3}, GetFloatDataInRange(-1.0f, 1.0f, 6));
        builder.AddNode("gelu", "Gelu", {"input"}, {"gelu_out"});
        builder.AddNode("relu", "Relu", {"gelu_out"}, {"output"});
        builder.MakeOutput<float>("output", std::vector<int64_t>{1, 2, 3});
      },
      21);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  RegisterQnnEpLibrary(registered_ep_device, session_options, "QNNExecutionProvider", provider_options);
  Ort::Session session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options);

  EXPECT_EQ(session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
            (std::vector<int64_t>{1, 2, 3}));
  AssertGeluTensorShapeInQnnGraph(dump_dir, {1, 2, 3});
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
  if (snapshot) {
    CompareQnnGraphDumps(ReadQnnGraphDumps(dump_dir), "Rank3GeluWithoutTransposeConsumerIsNotFlattened",
                         "session_snapshot/builder/opbuilder/gelu", "Gelu IR session snapshot");
  }
#else
  (void)snapshot;
#endif
}

}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
