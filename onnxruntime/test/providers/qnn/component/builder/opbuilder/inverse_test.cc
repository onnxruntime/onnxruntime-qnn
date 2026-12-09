// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// These rejections return in Inverse::ProcessInputs before QNN validation.
// The fixture's HTP default does not make them hardware-specific contracts.
void AssertInverseRejected(ONNXTensorElementDataType dtype,
                           const std::vector<int64_t>& shape,
                           const char* diagnostic) {
  g_mock_init_reg.clear();
  qnn::utils::UniqueNameGenerator().Reset();
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto node = MakeMockNodeUnit("Inverse", {MakeMockIODef("X", dtype, shape)},
                               {MakeMockIODef("Y", dtype, shape)}, "inverse", "com.microsoft", 1);
  const auto* builder = qnn::GetOpBuilder("Inverse");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, true);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find(diagnostic), std::string::npos);
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
}

}  // namespace

TEST(QnnUnit_Inverse_OpBuilderTest, RejectRankOne) {
  AssertInverseRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}, "rank >= 2");
}

TEST(QnnUnit_Inverse_OpBuilderTest, RejectNonTwoRows) {
  AssertInverseRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {3, 2}, "2x2");
}

TEST(QnnUnit_Inverse_OpBuilderTest, RejectNonTwoColumns) {
  AssertInverseRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}, "2x2");
}

TEST(QnnUnit_Inverse_OpBuilderTest, RejectFloat16) {
  AssertInverseRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {2, 2}, "only float input");
}

TEST(QnnUnit_Inverse_OpBuilderTest, RejectDynamicDimension) {
  AssertInverseRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 2, 2}, "shape");
}

TEST(QnnUnit_Inverse_OpBuilderTest, StaticAdjugateSigns) {
  g_mock_init_reg.clear();
  qnn::utils::UniqueNameGenerator().Reset();
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto node = MakeMockNodeUnit("Inverse", {MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{5, 2, 2})},
                               {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{5, 2, 2})},
                               "inverse", "com.microsoft", 1);
  const auto* builder = qnn::GetOpBuilder("Inverse");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  size_t count = 0;
  for (const auto& [name, tensor] : wrapper->GetModelTensorsMap()) {
    if (tensor.GetTensorType() != QNN_TENSOR_TYPE_STATIC) continue;
    ++count;
    EXPECT_EQ(tensor.GetTensorDims(), (std::vector<uint32_t>{4}));
    EXPECT_EQ(tensor.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    const auto& qnn_tensor = tensor.GetQnnTensor();
    EXPECT_EQ(qnn::GetQnnTensorQParams(qnn_tensor).encodingDefinition, QNN_DEFINITION_UNDEFINED);
    const auto& buffer = qnn::GetQnnTensorClientBuf(qnn_tensor);
    std::array<float, 4> values{};
    ASSERT_EQ(buffer.dataSize, sizeof(values));
    ASSERT_NE(buffer.data, nullptr);
    std::memcpy(values.data(), buffer.data, sizeof(values));
    EXPECT_EQ(values, (std::array<float, 4>{1.f, -1.f, -1.f, 1.f}));
  }
  EXPECT_EQ(count, 1u);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
