// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/qnn_node_group/reshape_gemm_fusion.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime::test {
namespace {

using namespace qnn;

struct ReshapeGemmValidation {
  size_t calls = 0;
  std::vector<std::string> input_names;
  std::vector<std::vector<uint32_t>> dimensions;
  std::vector<Qnn_TensorType_t> types;
};

Qnn_ErrorHandle_t RecordReshapeGemmValidation(Qnn_BackendHandle_t user_data, Qnn_OpConfig_t config) {
  auto& validation = *reinterpret_cast<ReshapeGemmValidation*>(user_data);
  ++validation.calls;
  EXPECT_STREQ(config.v1.typeName, "FullyConnected");
  EXPECT_EQ(config.v1.numOfInputs, 3u);
  EXPECT_EQ(config.v1.numOfOutputs, 1u);
  const auto append = [&](const Qnn_Tensor_t& tensor) {
    validation.input_names.emplace_back(GetQnnTensorName(tensor));
    const auto* dims = GetQnnTensorDims(tensor);
    validation.dimensions.emplace_back(dims, dims + GetQnnTensorRank(tensor));
    validation.types.push_back(GetQnnTensorType(tensor));
    EXPECT_EQ(GetQnnTensorDataType(tensor), QNN_DATATYPE_FLOAT_32);
  };
  for (uint32_t i = 0; i < config.v1.numOfInputs; ++i) append(config.v1.inputTensors[i]);
  for (uint32_t i = 0; i < config.v1.numOfOutputs; ++i) append(config.v1.outputTensors[i]);
  return QNN_SUCCESS;
}

}  // namespace

TEST(QnnUnit_ReshapeGemm_ComponentTest, ReshapeGemmFusion) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddTensorInt64("shape", {2}, {4, 2});
  g_mock_init_reg.AddTensorFloat("W", {2, 3}, std::vector<float>(6, 1.0f));
  g_mock_init_reg.AddTensorFloat("B", {3}, {1, 2, 3});
  OpBuilderTestContext fixture;
  InstallFakeGraphApiStubs(fixture.stub_ort_api);
  const auto graph_type_info = fixture.stub_ort_api.GetValueInfoTypeInfo;
  const auto graph_cast_info = fixture.stub_ort_api.CastTypeInfoToTensorInfo;
  const auto graph_dtype = fixture.stub_ort_api.GetTensorElementType;
  const auto graph_rank = fixture.stub_ort_api.GetDimensionsCount;
  const auto graph_dims = fixture.stub_ort_api.GetDimensions;
  SetupMockInitRegistryStubs(fixture);
  // Reshape validation queries real FakeValueInfo shapes and also unpacks maintained registry
  // handles for constants. Keep those two pointer representations distinct.
  static decltype(OrtApi::GetValueInfoTypeInfo) fake_type_info;
  static decltype(OrtApi::CastTypeInfoToTensorInfo) fake_cast_info;
  static decltype(OrtApi::GetTensorElementType) fake_dtype;
  static decltype(OrtApi::GetDimensionsCount) fake_rank;
  static decltype(OrtApi::GetDimensions) fake_dims;
  fake_type_info = graph_type_info;
  fake_cast_info = graph_cast_info;
  fake_dtype = graph_dtype;
  fake_rank = graph_rank;
  fake_dims = graph_dims;
  fixture.stub_ort_api.GetValueInfoTypeInfo = [](const OrtValueInfo* vi, const OrtTypeInfo** type) noexcept {
    if (g_mock_init_reg.vi_to_spec.find(vi) != g_mock_init_reg.vi_to_spec.end()) return StubMockGetValueInfoTypeInfo(vi, type);
    return fake_type_info(vi, type);
  };
  fixture.stub_ort_api.CastTypeInfoToTensorInfo = [](const OrtTypeInfo* info, const OrtTensorTypeAndShapeInfo** type) noexcept {
    if (info == reinterpret_cast<const OrtTypeInfo*>(&g_mock_type_info_sentinel)) {
      return StubMockCastTypeInfoToTensorInfo(info, type);
    }
    return fake_cast_info(info, type);
  };
  fixture.stub_ort_api.GetTensorElementType = [](const OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType* dtype) noexcept {
    if (info == reinterpret_cast<const OrtTensorTypeAndShapeInfo*>(&g_mock_shape_info_sentinel)) {
      return StubMockGetTensorElementType(info, dtype);
    }
    return fake_dtype(info, dtype);
  };
  fixture.stub_ort_api.GetDimensionsCount = [](const OrtTensorTypeAndShapeInfo* info, size_t* rank) noexcept {
    if (info == reinterpret_cast<const OrtTensorTypeAndShapeInfo*>(&g_mock_shape_info_sentinel)) {
      return StubMockGetDimensionsCount(info, rank);
    }
    return fake_rank(info, rank);
  };
  fixture.stub_ort_api.GetDimensions = [](const OrtTensorTypeAndShapeInfo* info, int64_t* dims, size_t rank) noexcept {
    if (info == reinterpret_cast<const OrtTensorTypeAndShapeInfo*>(&g_mock_shape_info_sentinel)) {
      return StubMockGetDimensions(info, dims, rank);
    }
    return fake_dims(info, dims, rank);
  };
  fixture.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo*, bool* output) noexcept -> OrtStatus* {
    *output = false;
    return nullptr;
  };

  OrtApi graph_api{};
  InstallFakeGraphApiStubs(graph_api);
  graph_api.ValueInfo_IsGraphOutput = fixture.stub_ort_api.ValueInfo_IsGraphOutput;
  FakeValueInfo x{"X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 2, 2}, nullptr, nullptr, {}};
  FakeValueInfo shape{"shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {2}, nullptr, nullptr, {}};
  FakeValueInfo reshaped{"reshaped", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 2}, nullptr, nullptr, {}};
  FakeValueInfo w{"W", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}, nullptr, nullptr, {}};
  FakeValueInfo b{"B", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {3}, nullptr, nullptr, {}};
  FakeValueInfo y{"Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 3}, nullptr, nullptr, {}};
  FakeNode reshape{"reshape", "Reshape", "", 14, {&x, &shape}, {&reshaped}, {}, 1};
  FakeNode gemm{"gemm", "Gemm", "", 13, {&reshaped, &w, &b}, {&y}, {}, 2};
  reshaped.producer = &reshape;
  reshaped.consumers = {&gemm};
  OrtGlobalApiOverride graph_api_guard(&graph_api);
  OrtNodeUnit reshape_unit(reshape.AsNode(), graph_api);
  OrtNodeUnit gemm_unit(gemm.AsNode(), graph_api);
  fixture.input_info = {{"X"}, {{"X", 0}}};
  fixture.output_info = {{"Y"}, {{"Y", 0}}};
  ReshapeGemmValidation validation;
  fixture.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&validation);
  fixture.qnn_interface.backendValidateOpConfig = RecordReshapeGemmValidation;
  auto wrapper = fixture.CreateWrapper({}, QnnBackendType::CPU);
  const std::unordered_map<const OrtNode*, const OrtNodeUnit*> units{
      {reshape.AsNode(), &reshape_unit}, {gemm.AsNode(), &gemm_unit}};
  const auto group = ReshapeGemmFusionGroup::TryFusion2(*wrapper, gemm_unit, units, {}, fixture.ort_logger);
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->GetTargetNodeUnit(), &gemm_unit);
  const auto claimed = group->GetNodeUnits();
  ASSERT_EQ(claimed.size(), 2u);
  EXPECT_EQ(claimed[0], &reshape_unit);
  EXPECT_EQ(claimed[1], &gemm_unit);
  EXPECT_EQ(validation.calls, 1u);
  EXPECT_EQ(validation.input_names, (std::vector<std::string>{"X", "W", "B", "Y"}));
  EXPECT_EQ(validation.dimensions, (std::vector<std::vector<uint32_t>>{{2, 2, 2}, {3, 2}, {3}, {4, 3}}));
  EXPECT_EQ(validation.types, (std::vector<Qnn_TensorType_t>{QNN_TENSOR_TYPE_APP_WRITE, QNN_TENSOR_TYPE_STATIC,
                                                             QNN_TENSOR_TYPE_STATIC, QNN_TENSOR_TYPE_APP_READ}));
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
