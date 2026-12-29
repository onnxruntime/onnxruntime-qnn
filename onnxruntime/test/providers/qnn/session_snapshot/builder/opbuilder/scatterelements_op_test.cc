// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <vector>
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/scatterelements/scatterelements_utils.h"

namespace onnxruntime::test {

namespace {
void AssertScatterElementsSessionSnapshot(const ScatterElementsSpec& spec) {
  auto options = MakeScatterElementsOptions(spec);

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  std::unique_ptr<ModelAndBuilder> fp32;
  CreateModelInMemory(fp32, BuildScatterElementsModel(spec), spec.opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(fp32->model_data, "g08_snapshot_f32", fp32->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto output = GetDataQuantParams<uint8_t>(
      gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
  const auto qdq = BuildScatterElementsQDQModel(spec);
  GetTestModelFn build = [qdq, output](ModelTestBuilder& model) {
    std::vector<QuantParams<uint8_t>> params{output};
    qdq(model, params);
  };
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build, spec.opset);
  ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model->model_data, "g08_session_snapshot", options,
                                                     ExpectedEPNodeAssignment::All));
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "", [&](const nlohmann::json& graph) { AssertScatterElementsGraph(graph, spec, &output); }, __FILE__);
}
}  // namespace

class QnnSnapshot_ScatterElements_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_ScatterElements_SessionTest, U8DynamicNone) {
  AssertScatterElementsSessionSnapshot(kScatterElementsSpecs[2]);
}

TEST_F(QnnSnapshot_ScatterElements_SessionTest, U8DynamicAdd) {
  AssertScatterElementsSessionSnapshot(kScatterElementsSpecs[3]);
}

TEST_F(QnnSnapshot_ScatterElements_SessionTest, U8DynamicMax) {
  AssertScatterElementsSessionSnapshot(kScatterElementsSpecs[4]);
}

TEST_F(QnnSnapshot_ScatterElements_SessionTest, U8DynamicMul) {
  AssertScatterElementsSessionSnapshot(kScatterElementsSpecs[5]);
}

}  // namespace onnxruntime::test

#endif
