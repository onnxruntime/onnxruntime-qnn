// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/upsample/upsample_specs.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename T>
std::vector<T> ChannelsLast(std::vector<T> values) {
  std::rotate(values.begin() + 1, values.begin() + 2, values.end());
  return values;
}

void AssertScalar(const nlohmann::json& params, const char* name, Qnn_DataType_t dtype, uint32_t value) {
  EXPECT_EQ(params.at(name), (nlohmann::json{{std::to_string(static_cast<uint32_t>(dtype)), value}}));
}

void CheckTranslation(const UpsampleSpec& spec) {
  ASSERT_EQ(spec.input_shape.size(), spec.output_shape.size());
  ASSERT_EQ(spec.scales.size(), spec.input_shape.size());
  for (size_t i = 0; i < spec.scales.size(); ++i) {
    EXPECT_EQ(static_cast<int64_t>(static_cast<float>(spec.input_shape[i]) * spec.scales[i]), spec.output_shape[i]);
  }
  const auto input_shape = ChannelsLast(spec.input_shape);
  const auto output_shape = ChannelsLast(spec.output_shape);
  g_mock_init_reg.clear();
  if (spec.opset > 7) {
    g_mock_init_reg.AddTensorFloat("scales", {static_cast<int64_t>(spec.scales.size())}, ChannelsLast(spec.scales));
  }
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"input"};
  ctx.input_info.indices = {{"input", 0}};
  ctx.output_info.names = {"output"};
  ctx.output_info.indices = {{"output", 0}};
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_TENSOR_NO_ERROR;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  int context_token{};
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "upsample"));
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output_shape);
  std::vector<OrtNodeUnitIODef> inputs{input};
  if (spec.opset > 7) {
    inputs.push_back(MakeMockIODef("scales", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                   std::vector<int64_t>{static_cast<int64_t>(spec.scales.size())}));
  }
  std::vector<FakeOpAttr> attrs;
  if (spec.mode) attrs.push_back(FakeOpAttr::MakeString("mode", spec.mode));
  // The builder consumes inferred shapes, not the opset-7 scales attribute.
  // ONNX shape inference and CPU numerical behavior remain in the legacy tests.
  auto node = MakeMockNodeUnit("Upsample", inputs, {output}, "upsample", kMSInternalNHWCDomain, spec.opset, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("Upsample");
  ASSERT_NE(builder, nullptr);
  const auto supported = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(supported.IsOK()) << supported.GetErrorMessage();
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto emitted = nodes.begin().value();
  AssertQnnGraphNode(emitted, spec.expected_qnn_type, {"input"}, {"output"});
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(tensors.size(), 2u);
  AssertQnnGraphTensor(tensors.at("input"), input_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), output_shape, QNN_DATATYPE_FLOAT_32);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("scales"));
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("input").GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(wrapper->GetQnnTensorWrapper("output").GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
  const auto& params = emitted.at("scalar_params");
  const bool linear = spec.mode && std::string(spec.mode) == "linear";
  if (std::string(spec.expected_qnn_type) == "Resize") {
    ASSERT_EQ(params.size(), linear ? 3u : 4u);
    AssertScalar(params, "exclude_outside", QNN_DATATYPE_BOOL_8, 0);
    AssertScalar(params, "transformation_mode", QNN_DATATYPE_UINT_32,
                 linear ? QNN_OP_RESIZE_TRANSFORMATION_MODE_ASYMMETRIC : QNN_OP_RESIZE_TRANSFORMATION_MODE_HALF_PIXEL);
    AssertScalar(params, "interpolation_mode", QNN_DATATYPE_UINT_32,
                 linear ? QNN_OP_RESIZE_INTERPOLATION_MODE_LINEAR : QNN_OP_RESIZE_INTERPOLATION_MODE_NEAREST);
    if (!linear) AssertScalar(params, "nearest_mode", QNN_DATATYPE_UINT_32, QNN_OP_RESIZE_NEAREST_MODE_ROUND_PREFER_FLOOR);
  } else {
    ASSERT_EQ(params.size(), linear ? 3u : 2u);
    AssertScalar(params, "align_corners", QNN_DATATYPE_BOOL_8, 0);
    AssertScalar(params, "half_pixel_centers", QNN_DATATYPE_BOOL_8, 0);
    if (linear) AssertScalar(params, "antialias", QNN_DATATYPE_BOOL_8, 0);
  }
}

void CheckRejected(const std::optional<std::vector<int64_t>>& input_shape,
                   const std::optional<std::vector<int64_t>>& output_shape,
                   const char* mode, const char* domain, const char* expected_error) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape);
  auto scales = MakeMockIODef("scales", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{4});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output_shape);
  auto node = MakeMockNodeUnit("Upsample", {input, scales}, {output}, "upsample", domain, 9, 0,
                               {FakeOpAttr::MakeString("mode", mode)});
  const auto* builder = qnn::GetOpBuilder("Upsample");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find(expected_error), std::string::npos) << status.GetErrorMessage();
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("input"));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("output"));
}

std::string CheckUpsample(qnn::QnnBackendType backend, const std::vector<int64_t>& input_shape,
                          const std::vector<int64_t>& output_shape) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  std::vector<float> scale_values(input_shape.size(), 1.0f);
  if (!input_shape.empty() && output_shape.size() == input_shape.size() && input_shape.back() != 0) {
    scale_values.back() = static_cast<float>(output_shape.back()) / static_cast<float>(input_shape.back());
  }
  const std::vector<int64_t> scales_shape{static_cast<int64_t>(scale_values.size())};
  g_mock_init_reg.AddTensorFloat("scales", scales_shape, scale_values);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, backend);
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape);
  auto scales = MakeMockIODef("scales", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, scales_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output_shape);
  auto node = MakeMockNodeUnit("Upsample", {input, scales}, {output}, "upsample", "", 9);
  auto status = qnn::GetOpBuilder("Upsample")->IsOpSupported(*wrapper, node, ctx.ort_logger);
  return status.IsOK() ? std::string{} : status.GetErrorMessage();
}

}  // namespace

class QnnUnit_Upsample_ParityTest : public ::testing::TestWithParam<UpsampleSpec> {};

TEST_P(QnnUnit_Upsample_ParityTest, EmitsExpectedResizeWithConnectedFp32Graph) {
  CheckTranslation(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_Upsample_ParityTest, ::testing::ValuesIn(kUpsampleParitySpecs),
    [](const ::testing::TestParamInfo<UpsampleSpec>& info) { return std::string(info.param.name); });

// Parity: unknown output shape for the legacy dynamic-scales model.
TEST(QnnUnit_Upsample_ParityValidationTest, DynamicScalesUnknownOutputRejected) {
  // Dynamic scales leave the spatial dimensions unknown while preserving rank.
  CheckRejected(std::vector<int64_t>{1, 3, 4, 4}, std::vector<int64_t>{1, 3, -1, -1}, "nearest", "",
                "Dynamic scales input is not supported");
}

class QnnUnit_Upsample_EnhancementTest : public ::testing::TestWithParam<UpsampleSpec> {};

TEST_P(QnnUnit_Upsample_EnhancementTest, EmitsExpectedResizeWithConnectedFp32Graph) {
  CheckTranslation(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_Upsample_EnhancementTest, ::testing::ValuesIn(kUpsampleEnhancementSpecs),
    [](const ::testing::TestParamInfo<UpsampleSpec>& info) { return std::string(info.param.name); });

TEST(QnnUnit_Upsample_EnhancementValidationTest, DynamicScalesDeclaredOutputRejectedDuringNhwcValidation) {
  CheckRejected(std::vector<int64_t>{1, 4, 4, 3}, std::vector<int64_t>{1, 6, 6, 3}, "nearest", kMSInternalNHWCDomain,
                "doesn't support dynamic scales input");
}

TEST(QnnUnit_Upsample_EnhancementValidationTest, BatchOrChannelResizeRejected) {
  for (const auto& shape : {std::vector<int64_t>{2, 3, 6, 6}, std::vector<int64_t>{1, 6, 6, 6}}) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    CheckRejected(std::vector<int64_t>{1, 3, 4, 4}, shape, "nearest", "", "may only change the spatial dimensions");
  }
}

TEST(QnnUnit_Upsample_EnhancementValidationTest, UnsupportedModeRejectedBeforeTranslation) {
  CheckRejected(std::vector<int64_t>{1, 3, 4, 4}, std::vector<int64_t>{1, 3, 6, 6}, "lanczos", "", "does not support mode");
}

TEST(QnnUnit_Upsample_EnhancementValidationTest, UnknownInputShapeRejectedBeforeTranslation) {
  CheckRejected(std::vector<int64_t>{1, 3, -1, 4}, std::vector<int64_t>{1, 3, 6, 6}, "nearest", "", "Cannot get input shape");
}

TEST(QnnUnit_Upsample_ComponentTest, ShortInputRank_AllBackendsRejectBeforeIndexing) {
  ASSERT_NE(qnn::GetOpBuilder("Upsample"), nullptr);
  for (auto backend : {qnn::QnnBackendType::CPU, qnn::QnnBackendType::GPU, qnn::QnnBackendType::HTP}) {
    for (size_t rank : {size_t{0}, size_t{1}, size_t{2}}) {
      SCOPED_TRACE("backend=" + std::to_string(static_cast<int>(backend)) + " rank=" + std::to_string(rank));
      auto error = CheckUpsample(backend, std::vector<int64_t>(rank, 1), std::vector<int64_t>(rank, 1));
      ASSERT_FALSE(error.empty());
      EXPECT_NE(error.find("input must have a rank >= 3"), std::string::npos);
    }
  }
}

TEST(QnnUnit_Upsample_ComponentTest, MismatchedOutputRank_AllBackendsRejectBeforeIndexing) {
  for (auto backend : {qnn::QnnBackendType::CPU, qnn::QnnBackendType::GPU, qnn::QnnBackendType::HTP}) {
    for (size_t rank : {size_t{0}, size_t{1}, size_t{2}, size_t{4}}) {
      SCOPED_TRACE("backend=" + std::to_string(static_cast<int>(backend)) + " output rank=" + std::to_string(rank));
      auto error = CheckUpsample(backend, {1, 1, 2}, std::vector<int64_t>(rank, 1));
      ASSERT_FALSE(error.empty());
      EXPECT_NE(error.find("input and output ranks must match"), std::string::npos);
    }
  }
}

TEST(QnnUnit_Upsample_ComponentTest, ValidRanks_AllBackendsSupportSpatialResize) {
  for (auto backend : {qnn::QnnBackendType::CPU, qnn::QnnBackendType::GPU, qnn::QnnBackendType::HTP}) {
    for (size_t rank : {size_t{3}, size_t{4}, size_t{5}}) {
      auto input_shape = std::vector<int64_t>(rank, 2);
      auto output_shape = input_shape;
      output_shape.back() = 4;
      EXPECT_TRUE(CheckUpsample(backend, input_shape, output_shape).empty());
    }
  }
}

TEST(QnnUnit_Upsample_ComponentTest, RankSix_NpuRejectsAndNonNpuSupportCheckSucceeds) {
  const std::vector<int64_t> shape(6, 1);
  auto error = CheckUpsample(qnn::QnnBackendType::HTP, shape, shape);
  ASSERT_FALSE(error.empty());
  EXPECT_NE(error.find("maximum rank is 5 on the NPU"), std::string::npos);
  EXPECT_TRUE(CheckUpsample(qnn::QnnBackendType::CPU, shape, shape).empty());
  EXPECT_TRUE(CheckUpsample(qnn::QnnBackendType::GPU, shape, shape).empty());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
