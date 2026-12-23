// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void AssertRandomNormalLikeShapeRejected(const std::optional<std::vector<int64_t>>& shape, const char* message) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  // MakeMockNodeUnit converts nullopt to a present scalar shape. Use the
  // maintained fake-graph API with an explicit HasShape override so the real
  // OrtNodeUnit constructor preserves unknown rank instead.
  FakeValueInfo input;
  input.name = "input";
  input.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  input.shape = shape.value_or(std::vector<int64_t>{});
  FakeValueInfo output;
  output.name = "output";
  output.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  output.shape = {2, 3};
  FakeNode fake_node;
  fake_node.name = "random_normal_like";
  fake_node.op_type = "RandomNormalLike";
  fake_node.since_version = 14;
  fake_node.inputs = {&input};
  fake_node.outputs = {&output};
  OrtApi api{};
  InstallFakeGraphApiStubs(api);
  if (!shape.has_value()) {
    api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* info) noexcept -> bool {
      return reinterpret_cast<const FakeValueInfo*>(info)->name != "input";
    };
  }
  OrtGlobalApiOverride global_guard(&api);
  OrtNodeUnit node(fake_node.AsNode(), api);
  ASSERT_EQ(node.Inputs().size(), 1u);
  ASSERT_EQ(node.Inputs()[0].shape, shape);
  const auto* builder = qnn::GetOpBuilder("RandomNormalLike");
  ASSERT_NE(builder, nullptr);
  // Invoke the translation validation boundary directly: IsOpSupported first
  // applies generic TensorInfo shape checks and would mask this builder guard.
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, true);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(message), std::string::npos) << status.GetErrorMessage();
  // The intended rejection precedes shape materialization and registration.
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("input"));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

}  // namespace

class QnnUnit_RandomNormalLike_OpBuilderTest : public ::testing::Test {};

TEST_F(QnnUnit_RandomNormalLike_OpBuilderTest, RejectsUnknownShapeBeforeTensorRegistration) {
  AssertRandomNormalLikeShapeRejected(std::nullopt, "Input shape is unknown");
}

TEST_F(QnnUnit_RandomNormalLike_OpBuilderTest, RejectsSymbolicDimensionBeforeTensorRegistration) {
  AssertRandomNormalLikeShapeRejected(std::vector<int64_t>{2, -1}, "Found symbolic/unknown dimension");
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
