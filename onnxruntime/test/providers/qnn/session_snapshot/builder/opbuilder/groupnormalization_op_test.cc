// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <memory>
#include <vector>

#include "test/providers/qnn/session_snapshot/session_snapshot.h"

#define QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT
#include "test/providers/qnn/test_support/builder/opbuilder/groupnormalization/groupnormalization_utils.h"
#undef QNN_GROUPNORMALIZATION_ENABLE_SESSION_TEST_SUPPORT

namespace onnxruntime::test {
namespace {

GetTestModelFn BuildGroupNormalizationQDQU16SessionModel(std::vector<QuantParams<uint16_t>>& output_params) {
  return [&output_params](ModelTestBuilder& qdq_builder) {
    // Run only the legacy CPU FP32 reference here. The Session Snapshot
    // constructs the real QNN session but does not run QNN inference.
    std::unique_ptr<ModelAndBuilder> reference;
    CreateModelInMemory(reference, BuildGroupNormalizationFp32ReferenceModel(), kGroupNormalizationOpset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(reference->model_data, "groupnormalization_snapshot_f32", reference->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(info.GetShape(), kGroupNormalizationQDQU16Shape);
    output_params = {GetDataQuantParams<uint16_t>({outputs[0].GetTensorData<float>(), info.GetElementCount()})};
    BuildGroupNormalizationQDQU16Model()(qdq_builder, output_params);
  };
}

}  // namespace

class QnnSnapshot_GroupNormalization_Session_QDQU16Test : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_GroupNormalization_Session_QDQU16Test, GroupNormQdqU16U16) {
  const auto options = MakeGroupNormalizationQDQU16ProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  std::vector<QuantParams<uint16_t>> output_params;
  AssertSessionSnapshotJson(
      BuildGroupNormalizationQDQU16SessionModel(output_params), options, kGroupNormalizationOpset,
      kGroupNormalizationQDQU16Name, "session_snapshot/builder/opbuilder/groupnormalization",
      [&output_params](const nlohmann::json& graph) {
        ASSERT_EQ(output_params.size(), 1u);
        AssertGroupNormalizationQDQU16Graph(graph, output_params[0]);
      });
}

}  // namespace onnxruntime::test

#endif
