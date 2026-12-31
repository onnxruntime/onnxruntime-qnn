// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime::test {

TEST(QnnUnit_Concat_ComponentTest, AllEmptyInputsRejectBeforeBackendValidation) {
  const std::vector<int64_t> empty_shape{1, 0, 4, 4};
  g_mock_init_reg.clear();
  g_mock_init_reg.AddTensorFloat("empty_initializer", empty_shape, {});

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  size_t validation_calls = 0;
  ctx.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&validation_calls);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle, Qnn_OpConfig_t) {
    ++*reinterpret_cast<size_t*>(handle);
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  ctx.input_info.names = {"empty_input"};
  ctx.input_info.indices["empty_input"] = 0;
  ctx.output_info.names = {"output"};
  ctx.output_info.indices["output"] = 0;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto node = MakeMockNodeUnit("Concat",
                               {MakeMockIODef("empty_input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, empty_shape),
                                MakeMockIODef("empty_initializer", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, empty_shape)},
                               {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, empty_shape)},
                               "Concat_node", "", 13, 0, {FakeOpAttr::MakeInt64("axis", 1)});
  const auto* builder = qnn::GetOpBuilder("Concat");
  ASSERT_NE(builder, nullptr);
  {
    OrtApi initializer_api = Ort::GetApi();
    initializer_api.GetValueInfoTypeInfo = ctx.stub_ort_api.GetValueInfoTypeInfo;
    initializer_api.CastTypeInfoToTensorInfo = ctx.stub_ort_api.CastTypeInfoToTensorInfo;
    initializer_api.GetDimensionsCount = ctx.stub_ort_api.GetDimensionsCount;
    initializer_api.GetDimensions = ctx.stub_ort_api.GetDimensions;
    OrtGlobalApiOverride api_override(&initializer_api);
    const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.GetErrorMessage(), "Concat operation requires at least one input without a 0 dimension");
  }
  EXPECT_EQ(validation_calls, 0u);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
