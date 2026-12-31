// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "test/providers/qnn/infra/mock_init_registry.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void CheckBiasEncoding(bool per_channel_weight, bool requantize, bool float_bias,
                       bool rank2_bias = false) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  constexpr float activation_scale = 0.02f;
  constexpr float weight_scale = 0.003f;
  constexpr float bias_scale = activation_scale * weight_scale;
  // Matching encodings must preserve codes above float's exact integer range.
  const std::vector<int32_t> codes = requantize ? std::vector<int32_t>{100, -200, 300, -400}
                                                : std::vector<int32_t>{16777217, -16777217, 2147483647, -2147483647};
  const std::vector<int64_t> bias_shape = rank2_bias ? std::vector<int64_t>{1, 4} : std::vector<int64_t>{4};
  std::vector<float> bias_scales(4, bias_scale);
  if (requantize) {
    for (size_t i = 0; i < bias_scales.size(); ++i) bias_scales[i] *= static_cast<float>(1 << i);
  }
  const auto* scale = g_mock_init_reg.AddTensorFloat("bias_scale", {4}, bias_scales);
  const auto* zero = g_mock_init_reg.AddTensorInt32("bias_zero", {4}, {0, 0, 0, 0});
  OrtNodeUnitIODef bias;
  if (float_bias) {
    g_mock_init_reg.AddTensorFloat("bias", bias_shape, {bias_scale, -bias_scale, 2 * bias_scale, -2 * bias_scale});
    bias = MakeMockIODef("bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, bias_shape);
  } else {
    g_mock_init_reg.AddTensorInt32("bias", bias_shape, codes);
    bias = MakeMockQDQIODef("bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                            bias_shape, scale, zero, rank2_bias ? 1 : 0);
  }
  auto node = MakeMockQDQNodeUnit("Gemm", {bias}, {}, "bias_encoding");
  auto activation = qnn::QnnQuantParamsWrapper::PerTensor(activation_scale, -128);
  auto weight = per_channel_weight
                    ? qnn::QnnQuantParamsWrapper::PerChannel(std::vector<float>(4, weight_scale),
                                                             std::vector<int32_t>(4, 0), 0)
                    : qnn::QnnQuantParamsWrapper::PerTensor(weight_scale, 0);
  std::vector<std::string> names;
  bool handled = false;
  const auto status = qnn::utils::ProcessBiasForQuantizedOp(*wrapper, ctx.ort_logger, node, bias,
                                                            activation, weight, names, handled);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(handled);
  ASSERT_EQ(names.size(), 1u);
  const auto& tensor = wrapper->GetQnnTensorWrapper(names[0]);
  EXPECT_EQ(tensor.GetTensorDims(), std::vector<uint32_t>({4}));
  const auto& quant = tensor.GetQnnQuantParams();
  EXPECT_EQ(quant.IsPerTensor(), !per_channel_weight);
  EXPECT_EQ(quant.IsPerChannel(), per_channel_weight);
  std::vector<float> actual_scales;
  ASSERT_TRUE(quant.GetScales(actual_scales).IsOK());
  ASSERT_EQ(actual_scales.size(), per_channel_weight ? 4u : 1u);
  for (float value : actual_scales) EXPECT_FLOAT_EQ(value, bias_scale);

  const auto& buffer = qnn::GetQnnTensorClientBuf(tensor.GetQnnTensor());
  ASSERT_EQ(buffer.dataSize, codes.size() * sizeof(int32_t));
  std::vector<int32_t> actual_codes(codes.size());
  std::memcpy(actual_codes.data(), buffer.data, buffer.dataSize);
  const std::vector<int32_t> expected = float_bias   ? std::vector<int32_t>{1, -1, 2, -2}
                                        : requantize ? std::vector<int32_t>{100, -400, 1200, -3200}
                                                     : codes;
  EXPECT_EQ(actual_codes, expected);
}

void CheckUniformAxisBias(bool bw_bias, bool bw_weight = false) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* scale = g_mock_init_reg.AddTensorFloat("scale", {4}, std::vector<float>(4, 0.125f));
  const OrtValueInfo* zero;
  if (bw_bias) {
    g_mock_init_reg.AddTensorInt4As8bit("bias", {1, 4}, {1, 2, 3, 4});
    zero = g_mock_init_reg.AddTensorInt4As8bit("zero", {4}, {0, 0, 0, 0});
  } else {
    g_mock_init_reg.AddTensorInt32("bias", {1, 4}, {1, 2, 3, 4});
    zero = g_mock_init_reg.AddTensorInt32("zero", {4}, {2, 2, 2, 2});
  }
  const auto type = bw_bias ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  auto bias = MakeMockQDQIODef("bias", type, std::vector<int64_t>{1, 4}, scale, zero, 1);
  auto node = MakeMockQDQNodeUnit("Gemm", {bias}, {}, "bias_encoding");
  auto activation = qnn::QnnQuantParamsWrapper::PerTensor(0.5f, 0);
  auto weight = bw_weight ? qnn::QnnQuantParamsWrapper::PerTensorBw(0.25f, 0, 4)
                          : qnn::QnnQuantParamsWrapper::PerTensor(0.25f, 0);
  std::vector<std::string> names;
  bool handled = false;
  const auto status = qnn::utils::ProcessBiasForQuantizedOp(*wrapper, ctx.ort_logger, node, bias,
                                                            activation, weight, names, handled);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(handled);
  ASSERT_EQ(names.size(), 1u);
  const auto& tensor = wrapper->GetQnnTensorWrapper(names[0]);
  const auto& params = tensor.GetQnnQuantParams().Get();
  if (bw_bias) {
    ASSERT_EQ(params.quantizationEncoding, QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET);
    EXPECT_EQ(params.bwScaleOffsetEncoding.bitwidth, 4u);
    EXPECT_FLOAT_EQ(params.bwScaleOffsetEncoding.scale, 0.125f);
    EXPECT_EQ(params.bwScaleOffsetEncoding.offset, 0);
  } else {
    ASSERT_EQ(params.quantizationEncoding, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.scaleOffsetEncoding.scale, 0.125f);
    EXPECT_EQ(params.scaleOffsetEncoding.offset, 0);
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor.GetQnnTensor());
    std::vector<int32_t> codes(4);
    ASSERT_EQ(buffer.dataSize, codes.size() * sizeof(int32_t));
    std::memcpy(codes.data(), buffer.data, buffer.dataSize);
    EXPECT_EQ(codes, std::vector<int32_t>({-1, 0, 1, 2}));
  }
}

}  // namespace

TEST(QnnUnit_BiasEncodingTest, Rank2AxisBiasPreservesExplicitBitwidth) {
  CheckUniformAxisBias(/*bw_bias=*/true);
}

TEST(QnnUnit_BiasEncodingTest, UniformScaleNonzeroOffsetRequantizesCodes) {
  CheckUniformAxisBias(/*bw_bias=*/false);
}

TEST(QnnUnit_BiasEncodingTest, BitwidthWeightRequantizesNonzeroOffset) {
  CheckUniformAxisBias(/*bw_bias=*/false, /*bw_weight=*/true);
}

TEST(QnnUnit_BiasEncodingTest, UniformPerChannelBiasWithPerTensorWeight) {
  CheckBiasEncoding(false, false, false);
}

TEST(QnnUnit_BiasEncodingTest, RequantizedBiasWithPerTensorWeight) {
  CheckBiasEncoding(false, true, false);
}

TEST(QnnUnit_BiasEncodingTest, FloatBiasWithPerTensorWeight) {
  CheckBiasEncoding(false, false, true);
}

TEST(QnnUnit_BiasEncodingTest, PerChannelWeightRetainsPerChannelBias) {
  CheckBiasEncoding(true, false, false);
}

TEST(QnnUnit_BiasEncodingTest, GemmRank2BiasUsesPerTensorEncodingAfterCollapse) {
  CheckBiasEncoding(false, false, false, true);
  CheckBiasEncoding(false, true, false, true);
  CheckBiasEncoding(false, false, true, true);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
