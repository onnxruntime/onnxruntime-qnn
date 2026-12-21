// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/array_feature_extractor/arrayfeatureextractor_specs.h"

namespace onnxruntime {
namespace test {

class QnnInteg_ArrayFeatureExtractorTest : public QnnHTPBackendTests {};

// Scalar indices are rejected by QNN, so the public session contract is CPU
// fallback with no QNN assignment. There is no generated QNN graph to snapshot.
TEST_F(QnnInteg_ArrayFeatureExtractorTest, Float32_ScalarIndex_FallsBackToCpu) {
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
  RunQnnModelTest(BuildArrayFeatureExtractorScalarIndexModel, {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}},
                  kArrayFeatureExtractorOnnxOpset,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-3f)});
}

}  // namespace test
}  // namespace onnxruntime
