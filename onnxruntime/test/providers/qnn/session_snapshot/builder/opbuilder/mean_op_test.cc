// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/mean/mean_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

inline GetTestModelFn BuildMeanQDQSessionModel(
    const MeanSpec& spec, std::optional<QuantParams<uint8_t>>* observed_output) {
  auto build_f32 = BuildMeanFp32Model(spec);
  auto build_qdq = BuildMeanQDQModel(spec, observed_output);
  return [build_f32, build_qdq, opset = spec.opset](ModelTestBuilder& builder) {
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, build_f32, opset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model->model_data, "mean_snapshot_f32", model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::vector<QuantParams<uint8_t>> output_qparams{
        GetDataQuantParams<uint8_t>(
            gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
    build_qdq(builder, output_qparams);
  };
}

}  // namespace

// Mean is not registered as a QDQ node group: keep the actual session's Q/DQ and
// float Add/Divide lowering rather than manufacturing a quantized Mean mock.
class QnnSnapshot_Mean_SessionTest : public QnnHTPBackendTests,
                                     public ::testing::WithParamInterface<MeanSpec> {};

TEST_P(QnnSnapshot_Mean_SessionTest, Case) {
  const auto& spec = GetParam();
  auto options = MakeMeanProviderOptions(spec);
  std::optional<QuantParams<uint8_t>> output_qparams;
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  // Preserve existing golden identity when aligning the source filename.
  AssertSessionSnapshotJson(
      BuildMeanQDQSessionModel(spec, &output_qparams), options, spec.opset, spec.name,
      "session_snapshot/builder/opbuilder/mean",
      [&spec, &output_qparams](const nlohmann::json& graph) { AssertMeanGraph(graph, spec, output_qparams); }, __FILE__);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Mean_SessionTest, ::testing::ValuesIn(kMeanSessionSpecs),
    [](const ::testing::TestParamInfo<MeanSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
