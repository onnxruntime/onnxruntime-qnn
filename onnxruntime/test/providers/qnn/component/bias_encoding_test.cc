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

void CheckBiasEncoding(const std::string& op, bool per_channel_weight, bool requantize, bool float_bias,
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
  auto node = MakeMockQDQNodeUnit(op, {bias}, {}, "bias_encoding");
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

}  // namespace

TEST(QnnUnit_BiasEncodingTest, UniformPerChannelBiasWithPerTensorWeight) {
  for (const std::string op : {"Conv", "Gemm"}) {
    SCOPED_TRACE(op);
    CheckBiasEncoding(op, false, false, false);
  }
}

TEST(QnnUnit_BiasEncodingTest, RequantizedBiasWithPerTensorWeight) {
  for (const std::string op : {"Conv", "Gemm"}) {
    SCOPED_TRACE(op);
    CheckBiasEncoding(op, false, true, false);
  }
}

TEST(QnnUnit_BiasEncodingTest, FloatBiasWithPerTensorWeight) {
  for (const std::string op : {"Conv", "Gemm"}) {
    SCOPED_TRACE(op);
    CheckBiasEncoding(op, false, false, true);
  }
}

TEST(QnnUnit_BiasEncodingTest, PerChannelWeightRetainsPerChannelBias) {
  for (const std::string op : {"Conv", "Gemm"}) {
    SCOPED_TRACE(op);
    CheckBiasEncoding(op, true, false, false);
  }
}

TEST(QnnUnit_BiasEncodingTest, GemmRank2BiasUsesPerTensorEncodingAfterCollapse) {
  CheckBiasEncoding("Gemm", false, false, false, true);
  CheckBiasEncoding("Gemm", false, true, false, true);
  CheckBiasEncoding("Gemm", false, false, true, true);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
