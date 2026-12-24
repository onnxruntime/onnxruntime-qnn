// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cmath>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/qlinear_conv/qlinearconv_specs.h"

namespace onnxruntime {
namespace test {
namespace {

MockNodeUnit MakeQLinearConvRejectionNode(const std::vector<int64_t>& shape,
                                          const std::string& auto_pad = "NOTSET") {
  return MakeMockNodeUnit(
      "QLinearConv",
      {MakeMockIODef("x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, shape),
       MakeMockIODef("x_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}),
       MakeMockIODef("x_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{}),
       MakeMockIODef("w", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{3, 2, 3, 3}),
       MakeMockIODef("w_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}),
       MakeMockIODef("w_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{}),
       MakeMockIODef("y_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{}),
       MakeMockIODef("y_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{})},
      {MakeMockIODef("y_q", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{1, 3, 3, 3})},
      "QLinearConv", "", 10, 0, {FakeOpAttr::MakeString("auto_pad", auto_pad)});
}

void AssertQLinearConvRejected(const std::vector<int64_t>& shape, const std::string& auto_pad,
                               const std::string& dynamic_parameter, const std::string& diagnostic) {
  g_mock_init_reg.clear();
  // The two legacy dynamic-qparam cases reject before any QNN validation.
  // Other scale/zp inputs are constants, so the named input is the actual cause.
  if (dynamic_parameter == "x_scale") {
    const auto x_params = QuantParams<uint8_t>::Compute(-1.0f, 1.0f);
    const auto w_params = QuantParams<uint8_t>::Compute(-0.3f, 0.3f);
    const auto y_params = QuantParams<uint8_t>::Compute(-4.0f, 4.0f);
    g_mock_init_reg.AddScalarUint8("x_zp", x_params.zero_point);
    g_mock_init_reg.AddScalarFloat("w_scale", w_params.scale);
    g_mock_init_reg.AddScalarUint8("w_zp", w_params.zero_point);
    g_mock_init_reg.AddScalarFloat("y_scale", y_params.scale);
    g_mock_init_reg.AddScalarUint8("y_zp", y_params.zero_point);
    std::vector<uint8_t> weight;
    for (const auto value : GetFloatDataInRange(-0.3f, 0.3f, 54)) {
      const float quantized = std::round(value / w_params.scale) + static_cast<float>(w_params.zero_point);
      weight.push_back(static_cast<uint8_t>(std::clamp(quantized, 0.0f, 255.0f)));
    }
    g_mock_init_reg.AddTensorUint8("w", {3, 2, 3, 3}, weight);
  } else {
    // Preserve the original DynamicZeroPoint literal scales and weight bytes.
    g_mock_init_reg.AddScalarFloat("x_scale", 0.02f);
    g_mock_init_reg.AddScalarFloat("w_scale", 0.02f);
    g_mock_init_reg.AddScalarFloat("y_scale", 0.04f);
    for (const auto* name : {"x_zp", "w_zp", "y_zp"}) {
      if (dynamic_parameter != name) g_mock_init_reg.AddScalarUint8(name, 128);
    }
    g_mock_init_reg.AddTensorUint8("w", {3, 2, 3, 3}, std::vector<uint8_t>(54, 128));
  }
  OpBuilderTestContext context;
  SetupMockInitRegistryStubs(context);
  qnn::ModelSettings settings{};
  auto wrapper = context.CreateWrapper(settings);
  auto node = MakeQLinearConvRejectionNode(shape, auto_pad);
  const auto* builder = qnn::GetOpBuilder("QLinearConv");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, context.ort_logger);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(diagnostic), std::string::npos);
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
}

}  // namespace

TEST(QnnUnit_QLinearConv_ComponentTest, DynamicScaleUnsupported) {
  AssertQLinearConvRejected({1, 2, 5, 5}, "NOTSET", "x_scale", "compile-time constants");
}

TEST(QnnUnit_QLinearConv_ComponentTest, DynamicZeroPointUnsupported) {
  AssertQLinearConvRejected({1, 2, 5, 5}, "NOTSET", "x_zp", "compile-time constants");
}

TEST(QnnUnit_QLinearConv_ComponentTest, Rank6Unsupported) {
  AssertQLinearConvRejected({1, 2, 3, 4, 5, 6}, "NOTSET", "", "only supports 1D");
}

TEST(QnnUnit_QLinearConv_ComponentTest, AutoPadUnsupported) {
  AssertQLinearConvRejected({1, 2, 5, 5}, "UNSUPPORTED", "", "does not support 'auto_pad'");
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !ORT_MINIMAL_BUILD && QNN_EP_INTERNAL_SYMBOL_ACCESS
