// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cmath>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/test_support/builder/opbuilder/identity/identity_utils.h"

namespace onnxruntime::test {
namespace {

// Common qparam adjustment; stub backend, no session or device validation.
void CheckOutputScale(float factor, bool expect_snap) {
  auto spec = kIdentitySpecs[0];
  spec.output_scale_factor = factor;
  OpBuilderTestContext ctx;
  auto node = MakeIdentityNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("Identity");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const auto& tensors = wrapper->GetModelTensorsMap();
  ASSERT_NE(tensors.find("data"), tensors.end());
  ASSERT_NE(tensors.find("output"), tensors.end());
  const auto& input = qnn::GetQnnTensorQParams(tensors.at("data").GetQnnTensor());
  const auto& output = qnn::GetQnnTensorQParams(tensors.at("output").GetQnnTensor());
  const auto expected = IdentityInputQparams(spec);
  EXPECT_EQ(input.quantizationEncoding, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_EQ(output.quantizationEncoding, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(input.scaleOffsetEncoding.scale, expected.scale);
  EXPECT_FLOAT_EQ(output.scaleOffsetEncoding.scale, expected.scale * (expect_snap ? 1.0f : factor));
  EXPECT_EQ(output.scaleOffsetEncoding.offset, input.scaleOffsetEncoding.offset);
}

}  // namespace

TEST(QnnUnit_Identity_ComponentTest, NearlyEqualOutputScaleSnapsToInput) {
  CheckOutputScale(std::nextafter(1.0f, 2.0f), true);
}

TEST(QnnUnit_Identity_ComponentTest, LegacyPerturbationPreservesOutputScale) {
  CheckOutputScale(1.0001f, false);
}

TEST(QnnUnit_Identity_ComponentTest, DistinctOutputScalePreserved) {
  CheckOutputScale(2.0f, false);
}

}  // namespace onnxruntime::test

#endif
