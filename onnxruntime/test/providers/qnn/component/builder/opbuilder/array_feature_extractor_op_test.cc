// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/array_feature_extractor/array_feature_extractor_specs.h"

namespace onnxruntime {
namespace test {
namespace {

void AssertArrayFeatureExtractorRejection(ONNXTensorElementDataType data_type,
                                          const std::vector<int64_t>& input_shape,
                                          const std::vector<int64_t>& indices_shape,
                                          const std::vector<int64_t>& indices,
                                          bool omit_indices, const char* reason) {
  g_mock_init_reg.clear();
  if (!omit_indices) {
    MockInitSpec initializer;
    initializer.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    initializer.dims = indices_shape;
    initializer.raw_bytes.resize(indices.size() * sizeof(int64_t));
    std::memcpy(initializer.raw_bytes.data(), indices.data(), initializer.raw_bytes.size());
    g_mock_init_reg.Add("indices", std::move(initializer));
  }
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  std::vector<OrtNodeUnitIODef> inputs{MakeMockIODef("input", data_type, input_shape)};
  if (!omit_indices) inputs.push_back(MakeMockIODef("indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, indices_shape));
  auto node = MakeMockNodeUnit("ArrayFeatureExtractor", inputs,
                               {MakeMockIODef("output", data_type, std::vector<int64_t>{2, 1})},
                               "afe_node", kArrayFeatureExtractorMlDomain, kArrayFeatureExtractorMlOpset);
  const auto* builder = qnn::GetOpBuilder("ArrayFeatureExtractor");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(reason), std::string::npos) << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

// Parity: scalar indices are rejected before backend validation/graph emission.
TEST(QnnUnit_ArrayFeatureExtractor_OpBuilderTest, ScalarIndicesRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {3, 5}, {}, {2}, false, "scalar (rank-0) Y");
}

// Enhancements: distinct rejection contracts; deliberately invalid shapes or
// index values are named explicitly rather than used as translation scenarios.
TEST(QnnUnit_ArrayFeatureExtractor_EnhancementTest, DoubleDataRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, {2, 5}, {1}, {0}, false, "double or string");
}

TEST(QnnUnit_ArrayFeatureExtractor_EnhancementTest, StringDataRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING, {2, 5}, {1}, {0}, false, "double or string");
}

TEST(QnnUnit_ArrayFeatureExtractor_EnhancementTest, DynamicDataDimensionRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, -1}, {1}, {0}, false, "Cannot get shape");
}

TEST(QnnUnit_ArrayFeatureExtractor_EnhancementTest, MissingIndicesRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, 5}, {1}, {0}, true, "exactly two inputs");
}

TEST(QnnUnit_ArrayFeatureExtractor_EnhancementTest, StaticIndexAtAxisLengthRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, 5}, {1}, {5}, false, "out-of-bounds");
}

TEST(QnnUnit_ArrayFeatureExtractor_EnhancementTest, StaticIndexBelowNegativeAxisLengthRejected) {
  AssertArrayFeatureExtractorRejection(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, 5}, {1}, {-6}, false, "out-of-bounds");
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
