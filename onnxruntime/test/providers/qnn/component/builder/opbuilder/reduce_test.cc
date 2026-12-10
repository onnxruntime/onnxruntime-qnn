// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void RejectAxes(const std::vector<int64_t>& shape, bool noop, const char* diagnostic) {
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto data = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto axes = MakeMockIODef("axes", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1});
  auto unit = MakeMockNodeUnit("ReduceL2", {data, axes}, {output}, "reduce", "", 18, 0,
                               {FakeOpAttr::MakeInt64("noop_with_empty_axes", noop ? 1 : 0)});
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, true);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(diagnostic), std::string::npos);
  // Processing input precedes axes validation; no output or decomposition tensor may be emitted.
  EXPECT_EQ(wrapper->GetModelTensorsMap().size(), 1u);
  EXPECT_EQ(wrapper->GetModelTensorsMap().count("output"), 0u);
}

void RejectPerChannel(bool input_per_channel) {
  g_mock_init_reg.clear();
  const auto* scales = g_mock_init_reg.AddTensorFloat("scales", {2}, {0.1f, 0.2f});
  const auto* zero_points = g_mock_init_reg.AddTensorUint8("zero_points", {2}, {128, 128});
  const auto* scale = g_mock_init_reg.AddScalarFloat("scale", 0.1f);
  const auto* zero_point = g_mock_init_reg.AddScalarUint8("zero_point", 128);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  // Both channel dimensions are two; default Q/DQ axis=1 is valid for these shapes.
  auto data = MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{2, 2},
                               input_per_channel ? scales : scale, input_per_channel ? zero_points : zero_point);
  auto output = MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{1, 2},
                                 input_per_channel ? scale : scales, input_per_channel ? zero_point : zero_points);
  auto unit = MakeMockQDQNodeUnit("ReduceL2", {data}, {output}, "reduce", "", 13, 0,
                                  {FakeOpAttr::MakeInt64s("axes", {0}), FakeOpAttr::MakeInt64("keepdims", 1)});
  const auto* builder = qnn::GetOpBuilder("ReduceL2");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, unit, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find("ReduceL2 operator does not support per-channel quantized input/output"),
            std::string::npos);
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
}

}  // namespace

TEST(QnnUnit_ReduceL2_ComponentTest, RejectDynamicAxes) {
  RejectAxes({2}, false, "must be an initializer");
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectNonVectorAxes) {
  RejectAxes({1, 2}, false, "must have shape [M]");
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectEmptyAxesNoOp) {
  RejectAxes({0}, true, "does not support NoOp for reduction operators with empty axes");
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectPerChannelInput) {
  RejectPerChannel(true);
}

TEST(QnnUnit_ReduceL2_ComponentTest, RejectPerChannelOutput) {
  RejectPerChannel(false);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
