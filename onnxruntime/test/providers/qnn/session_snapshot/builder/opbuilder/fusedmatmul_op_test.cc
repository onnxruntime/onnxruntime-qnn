// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

#define QNN_FUSED_MAT_MUL_SESSION_TEST
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_utils.h"
#undef QNN_FUSED_MAT_MUL_SESSION_TEST

namespace onnxruntime::test {
namespace {

template <typename QType>
void RunFusedMatMulQDQSessionSnapshot(const FusedMatMulSpec& spec) {
  auto options = MakeFusedMatMulQDQProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif

  const auto inputs = MakeFusedMatMulInputs(spec);
  std::unique_ptr<ModelAndBuilder> reference;
  CreateModelInMemory(reference, BuildFusedMatMulFloatModel(spec, inputs), kFusedMatMulOpset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(reference->model_data, "fused_matmul_snapshot_reference", reference->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(info.GetShape(), spec.output_shape);
  const auto output_params = GetDataQuantParams<QType>({outputs[0].GetTensorData<float>(), info.GetElementCount()});
  auto qdq = BuildFusedMatMulQDQModel<QType>(spec, inputs);
  auto build = [qdq = std::move(qdq), params = std::vector{output_params}](ModelTestBuilder& builder) mutable {
    qdq(builder, params);
  };
  auto assert_graph = [&](const nlohmann::json& graph) {
    AssertFusedMatMulQDQGraph(graph, spec, inputs, output_params);
  };
  AssertSessionSnapshotJson(build, options, kFusedMatMulOpset, spec.name, "", assert_graph);
}

}  // namespace

class QnnSnapshot_FusedMatMul_Session_QDQTest : public QnnHTPBackendTests,
                                                public ::testing::WithParamInterface<FusedMatMulSpec> {};

TEST_P(QnnSnapshot_FusedMatMul_Session_QDQTest, Case) {
  const auto& spec = GetParam();
  if (spec.data == FusedMatMulData::QDQU16) {
    RunFusedMatMulQDQSessionSnapshot<uint16_t>(spec);
  } else {
    RunFusedMatMulQDQSessionSnapshot<uint8_t>(spec);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_FusedMatMul_Session_QDQTest, ::testing::ValuesIn(kFusedMatMulQDQSpecs),
    [](const ::testing::TestParamInfo<FusedMatMulSpec>& info) { return info.param.name; });

}  // namespace onnxruntime::test

#endif  // Internal symbols and legacy HTP compile guards
