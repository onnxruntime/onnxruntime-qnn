// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <string>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/array_feature_extractor/arrayfeatureextractor_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void CheckArrayFeatureExtractorSnapshot(const ArrayFeatureExtractorSpec& spec) {
  g_mock_init_reg.clear();
  if (spec.static_indices) {
    MockInitSpec indices;
    indices.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    indices.dims = spec.indices_shape;
    indices.raw_bytes.resize(spec.indices.size() * sizeof(int64_t));
    std::memcpy(indices.raw_bytes.data(), spec.indices.data(), indices.raw_bytes.size());
    g_mock_init_reg.Add("indices", std::move(indices));
  }
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp,
                                            spec.static_indices ? std::vector<std::string>{"input"}
                                                                : std::vector<std::string>{"input", "indices"},
                                            {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto node = MakeMockNodeUnit("ArrayFeatureExtractor",
                               {MakeMockIODef("input", spec.data_type, spec.input_shape),
                                MakeMockIODef("indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, spec.indices_shape)},
                               {MakeMockIODef("output", spec.data_type, spec.output_shape)},
                               "afe_node", kArrayFeatureExtractorMlDomain, kArrayFeatureExtractorMlOpset);
  const auto* builder = qnn::GetOpBuilder("ArrayFeatureExtractor");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  if (spec.static_indices) {
    const auto& tensor = wrapper->GetQnnTensorWrapper("indices").GetQnnTensor();
    const auto& bytes = qnn::GetQnnTensorClientBuf(tensor);
    ASSERT_EQ(bytes.dataSize, spec.indices.size() * sizeof(int32_t));
    ASSERT_NE(bytes.data, nullptr);
    for (size_t i = 0; i < spec.indices.size(); ++i) {
      int32_t actual = 0;
      std::memcpy(&actual, static_cast<const uint8_t*>(bytes.data) + i * sizeof(actual), sizeof(actual));
      const auto expected = spec.indices[i] < 0 ? spec.indices[i] + spec.input_shape.back() : spec.indices[i];
      EXPECT_EQ(actual, expected);
    }
  }
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertArrayFeatureExtractorGraph(wrapper->GetQnnJSONGraph(), spec,
                                                           "input", "indices", "output"));
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/array_feature_extractor");
}

}  // namespace

class QnnSnapshot_ArrayFeatureExtractor_OpBuilderTest : public ::testing::TestWithParam<ArrayFeatureExtractorSpec> {};

TEST_P(QnnSnapshot_ArrayFeatureExtractor_OpBuilderTest, Case) {
  CheckArrayFeatureExtractorSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ArrayFeatureExtractor_OpBuilderTest, ::testing::ValuesIn(kArrayFeatureExtractorParitySpecs),
    [](const ::testing::TestParamInfo<ArrayFeatureExtractorSpec>& info) { return std::string(info.param.name); });

TEST(QnnSnapshot_ArrayFeatureExtractor_OpBuilder_EnhancementTest, Int32_DynamicInt64Indices) {
  CheckArrayFeatureExtractorSnapshot(kArrayFeatureExtractorDynamicIntegerSpec);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
