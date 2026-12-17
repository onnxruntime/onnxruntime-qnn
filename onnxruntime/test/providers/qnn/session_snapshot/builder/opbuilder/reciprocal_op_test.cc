// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reciprocal/reciprocal_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
GetTestModelFn BuildArithmeticSessionQDQ(const GetTestModelFn& f32, const GetTestQDQModelFn<QType>& qdq, int opset) {
  return [f32, qdq, opset](ModelTestBuilder& builder) {
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, f32, opset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model->model_data, "arithmetic_snapshot_f32", model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::vector<QuantParams<QType>> params{GetDataQuantParams<QType>(
        gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
    qdq(builder, params);
  };
}

}  // namespace

class QnnSnapshot_Reciprocal_SessionTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<ReciprocalSpec> {};

TEST_P(QnnSnapshot_Reciprocal_SessionTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = ReciprocalProviderOptions(spec);
  if (mode == "u8") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const auto f32 = BuildReciprocalF32(spec);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  GetTestModelFn model;
  if (mode == "float32")
    model = f32;
  else if (mode == "float16")
    model = BuildReciprocalFP16(spec);
  else
    model = BuildArithmeticSessionQDQ<uint8_t>(f32, BuildReciprocalQDQ<uint8_t>(spec), spec.opset);
  AssertSessionSnapshotJson(model, options, spec.opset, spec.name, "", [&spec](const nlohmann::json& graph) { CheckReciprocalGraph(graph, spec); }, __FILE__);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Reciprocal_SessionTest, ::testing::ValuesIn(kReciprocalSpecs),
    [](const ::testing::TestParamInfo<ReciprocalSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
