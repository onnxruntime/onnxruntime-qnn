// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include <memory>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/array_feature_extractor/array_feature_extractor_specs.h"

namespace onnxruntime {
namespace test {

class QnnInteg_ArrayFeatureExtractor_IntegrationTest : public QnnHTPBackendTests {};

// Scalar indices are rejected by QNN, so the public session contract is CPU
// fallback with no QNN assignment. There is no generated QNN graph to snapshot.
TEST_F(QnnInteg_ArrayFeatureExtractor_IntegrationTest, Float32_ScalarIndex_FallsBackToCpu) {
  ProviderOptions provider_options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  provider_options["num_graph_prepare_threads"] = "1";
#endif
  TryEnableQNNSaver(provider_options);

  auto BuildArrayFeatureExtractorScalarIndexModel = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("input", {3, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    builder.MakeInitializer<int64_t>("indices", {}, {2});
    // Preserve the legacy undeclared output shape for scalar indices.
    builder.MakeOutput("output");
    builder.AddNode("afe_node", "ArrayFeatureExtractor", {"input", "indices"}, {"output"},
                    kArrayFeatureExtractorMlDomain, {});
    auto* opset = builder.model_.add_opset_import();
    opset->set_domain(kArrayFeatureExtractorMlDomain);
    opset->set_version(kArrayFeatureExtractorMlOpset);
  };
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildArrayFeatureExtractorScalarIndexModel, kArrayFeatureExtractorOnnxOpset);
  ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model->model_data, "QNN_EP_TestLogID", provider_options,
                                                     ExpectedEPNodeAssignment::None));
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))
