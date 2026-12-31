// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

namespace {

void CheckMixedPrecisionNativeBiasRejected(ONNXTensorElementDataType activation_type,
                                           ONNXTensorElementDataType output_type) {
  QnnRealHtpBackendContext backend;
  if (!backend.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";

  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Gemm");
  ASSERT_NE(builder, nullptr);

  for (const auto& bias_shape : {std::vector<int64_t>{8}, std::vector<int64_t>{1, 8}}) {
    SCOPED_TRACE(bias_shape.size());
    g_mock_init_reg.clear();
    const auto* scale = g_mock_init_reg.AddScalarFloat("scale", 0.01f);

    OpBuilderTestContext ctx;
    SetupMockInitRegistryStubs(ctx);
    ctx.qnn_validator_interface = backend.qnn_interface;
    ctx.validator_backend_handle = backend.backend_handle;
    auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});

    auto activation = MakeMockQDQIODef("A", activation_type, std::vector<int64_t>{2, 16}, scale);
    auto weight = MakeMockQDQIODef("B", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                   std::vector<int64_t>{16, 8}, scale);
    auto bias = MakeMockIODef("C", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, bias_shape);
    auto output = MakeMockQDQIODef("Y", output_type, std::vector<int64_t>{2, 8}, scale);
    auto node_unit = MakeMockQDQNodeUnit("Gemm", {activation, weight, bias}, {output}, "gemm");

    ASSERT_EQ(wrapper->GetTensorType("C"), QNN_TENSOR_TYPE_NATIVE);
    const auto status = builder->IsOpSupported(*wrapper, node_unit, ctx.ort_logger);
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find("FullyConnected + Add decomposition"), std::string::npos)
        << status.GetErrorMessage();
    EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
  }
}

enum class GemmEncoding {
  PerTensor,
  PerChannelActivation,
  PerChannelWeight,
  BlockWeight,
};

void CheckQuantizedGemmBias(GemmEncoding encoding) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("Gemm");
  ASSERT_NE(builder, nullptr);

  const bool blocked = encoding == GemmEncoding::BlockWeight;
  const auto act_type = blocked ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const auto* scale = g_mock_init_reg.AddScalarFloat("scale", 0.125f);
  const auto* act_scale = encoding == GemmEncoding::PerChannelActivation
                              ? g_mock_init_reg.AddTensorFloat("a_scale", {16}, std::vector<float>(16, 0.125f))
                              : scale;
  const auto* weight_scale = scale;
  if (blocked) {
    // Two blocks along K, each spanning eight rows of the [K, N] weight.
    weight_scale = g_mock_init_reg.AddTensorFloat("b_scale", {2, 4}, std::vector<float>(8, 0.125f));
  } else if (encoding == GemmEncoding::PerChannelWeight) {
    weight_scale = g_mock_init_reg.AddTensorFloat("b_scale", {4}, std::vector<float>(4, 0.125f));
  }
  g_mock_init_reg.AddTensorUint8("B", {16, 4}, std::vector<uint8_t>(64, 128));
  const auto* bias_scale = g_mock_init_reg.AddTensorFloat("c_scale", {4}, std::vector<float>(4, 0.015625f));
  const auto* zero = g_mock_init_reg.AddTensorInt32("c_zero", {4}, {0, 0, 0, 0});
  g_mock_init_reg.AddTensorInt32("C", {1, 4}, {1, 2, 3, 4});
  auto activation = MakeMockQDQIODef("A", act_type, std::vector<int64_t>{2, 16}, act_scale);
  auto weight = MakeMockQDQIODef("B", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                 std::vector<int64_t>{16, 4}, weight_scale);
  auto bias = MakeMockQDQIODef("C", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                               std::vector<int64_t>{1, 4}, bias_scale, zero, 1);
  auto output = MakeMockQDQIODef("Y", act_type, std::vector<int64_t>{2, 4}, scale);
  auto node = MakeMockQDQNodeUnit("Gemm", {activation, weight, bias}, {output}, "gemm");
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, /*do_op_validation=*/false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  if (blocked) {
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("B").GetQnnQuantParams().Get().quantizationEncoding,
              QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK);
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("C_fp16").GetTensorDataType(), QNN_DATATYPE_FLOAT_16);
  } else if (encoding == GemmEncoding::PerChannelActivation || encoding == GemmEncoding::PerChannelWeight) {
    ASSERT_TRUE(wrapper->IsQnnTensorWrapperExist("C"));
    EXPECT_TRUE(wrapper->GetQnnTensorWrapper("C").GetQnnQuantParams().IsPerChannel());
  } else {
    ASSERT_TRUE(wrapper->IsQnnTensorWrapperExist("gemm_bias_1d"));
    EXPECT_TRUE(wrapper->GetQnnTensorWrapper("gemm_bias_1d").GetQnnQuantParams().IsPerTensor());
  }
}

}  // namespace

TEST(QnnUnitGemmComponentTest, PerTensorWeightCollapsesPerAxisBias) {
  CheckQuantizedGemmBias(GemmEncoding::PerTensor);
}

TEST(QnnUnitGemmComponentTest, PerChannelActivationKeepsGenericBias) {
  CheckQuantizedGemmBias(GemmEncoding::PerChannelActivation);
}

TEST(QnnUnitGemmComponentTest, PerChannelWeightKeepsGenericBias) {
  CheckQuantizedGemmBias(GemmEncoding::PerChannelWeight);
}

TEST(QnnUnitGemmComponentTest, BlockWeightKeepsFp16Bias) {
  CheckQuantizedGemmBias(GemmEncoding::BlockWeight);
}

TEST(QnnUnitGemmComponentTest, MixedPrecisionU16ActivationU8OutputNativeBiasRejected) {
  CheckMixedPrecisionNativeBiasRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
}

TEST(QnnUnitGemmComponentTest, MixedPrecisionU8ActivationU16OutputNativeBiasRejected) {
  CheckMixedPrecisionNativeBiasRejected(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
