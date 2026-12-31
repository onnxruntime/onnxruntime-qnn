// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/integration/qnn_test_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_specs.h"

namespace onnxruntime::test {

namespace {

TestInputDef<float> MakeBernoulliInput(const BernoulliSpec& spec) {
  return {spec.shape, false, spec.probabilities};
}

GetTestModelFn BuildBernoulliModel(const BernoulliSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    builder.graph_->set_name(spec.graph_name);
    MakeTestInput<float>(builder, "prob", MakeBernoulliInput(spec));
    std::vector<ONNX_NAMESPACE::AttributeProto> attributes;
    if (spec.dtype.has_value()) {
      attributes.push_back(MakeAttribute("dtype", *spec.dtype));
    }
    builder.AddNode("Bernoulli", "Bernoulli", {"prob"}, {"out"}, kOnnxDomain, attributes);
    builder.MakeOutput("out");
  };
}

void RunBernoulliSessionConstruction(const BernoulliSpec& spec) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildBernoulliModel(spec), spec.opset);

  RegisteredQnnEp ep{kQnnExecutionProvider};
  ASSERT_TRUE(ep.valid) << ep.error_message;

  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
#if defined(__linux__) && defined(__x86_64__)
  // Match the legacy HTP device selection on Linux x86_64.
  constexpr auto device_type = OrtHardwareDeviceType_NPU;
#else
  const auto device_type = QnnHtpDeviceType();
#endif
  ASSERT_TRUE(MakeQnnHtpSessionOptions(ep, so, {}, device_type))
      << "Failed to attach the QNN HTP backend to device type " << device_type;
  // Preserve the legacy construction oracle; this does not prove QNN node assignment.
  ASSERT_NO_THROW({
    Ort::Session session(*ort_env, model->model_data.data(), model->model_data.size(), so);
  });
}

}  // namespace

class QnnInteg_Bernoulli_IntegrationTest : public QnnHTPBackendTests {};

// Parity: exact legacy models/options and constructor assertion, without inference.
TEST_F(QnnInteg_Bernoulli_IntegrationTest, Bernoulli_Float32_HTP) {
  RunBernoulliSessionConstruction(kBernoulliFloat32Spec);
}

TEST_F(QnnInteg_Bernoulli_IntegrationTest, Bernoulli_Int32Output_HTP) {
  RunBernoulliSessionConstruction(kBernoulliInt32OutputSpec);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))
