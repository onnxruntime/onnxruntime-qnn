// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_specs.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime::test {

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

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

  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  ProviderOptions options;
#if defined(_WIN32)
  options["backend_path"] = "QnnHtp.dll";
#else
  options["backend_path"] = "libQnnHtp.so";
#endif

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnEpLibrary(registered_ep_device, so, kQnnExecutionProvider, options);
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

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD)
