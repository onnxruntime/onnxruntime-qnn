// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {
struct ScalarSpec {
  const char* name;
  ONNXTensorElementDataType type;
  Qnn_DataType_t qnn_type;
  uint16_t bits;
};
const std::vector<ScalarSpec> kScalarSpecs{
    {"Reciprocal_Basic_FLOAT", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_DATATYPE_FLOAT_32, 0},
    {"Reciprocal_Basic_FP16", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, QNN_DATATYPE_FLOAT_16, 0x3c00},
    {"Reciprocal_QU8", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, QNN_DATATYPE_UFIXED_POINT_8, 51}};
}  // namespace

// Common scalar/state lowering, with HTP input encodings; no device execution.
class QnnUnit_Reciprocal_ComponentTest : public ::testing::Test, public ::testing::WithParamInterface<ScalarSpec> {};

TEST_P(QnnUnit_Reciprocal_ComponentTest, ScalarNumeratorMatchesInputEncoding) {
  const auto& spec = GetParam();
  const auto* builder = qnn::GetOpBuilder("Reciprocal");
  ASSERT_NE(builder, nullptr);
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings);
  auto input = MakeMockIODef("input", spec.type, std::vector<int64_t>{2, 2});
  auto output = MakeMockIODef("output", spec.type, std::vector<int64_t>{2, 2});
  if (spec.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    const auto scale = g_mock_init_reg.AddScalarFloat("scale", 5.0f / 255.0f);
    const auto zero = g_mock_init_reg.AddScalarUint8("zero", 0);
    input = MakeMockQDQIODef("input", spec.type, std::vector<int64_t>{2, 2}, scale, zero);
    output = MakeMockQDQIODef("output", spec.type, std::vector<int64_t>{2, 2}, scale, zero);
  }
  auto node = spec.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                  ? MakeMockQDQNodeUnit("Reciprocal", {input}, {output}, "reciprocal", "", 13)
                  : MakeMockNodeUnit("Reciprocal", {input}, {output}, "reciprocal", "", 13);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  size_t static_count = 0;
  for (const auto& [name, tensor_wrapper] : wrapper->GetModelTensorsMap()) {
    const auto& tensor = tensor_wrapper.GetQnnTensor();
    if (qnn::GetQnnTensorType(tensor) != QNN_TENSOR_TYPE_STATIC) continue;
    ++static_count;
    EXPECT_EQ(qnn::GetQnnTensorDataType(tensor), spec.qnn_type);
    ASSERT_EQ(qnn::GetQnnTensorRank(tensor), 1u);
    EXPECT_EQ(qnn::GetQnnTensorDims(tensor)[0], 1u);
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    ASSERT_NE(buffer.data, nullptr);
    if (spec.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      ASSERT_EQ(buffer.dataSize, sizeof(float));
      float value = 0;
      std::memcpy(&value, buffer.data, sizeof(value));
      EXPECT_FLOAT_EQ(value, 1.0f);
    } else if (spec.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
      ASSERT_EQ(buffer.dataSize, sizeof(uint8_t));
      EXPECT_EQ(*static_cast<const uint8_t*>(buffer.data), spec.bits);
      const auto& params = tensor_wrapper.GetQnnQuantParams().Get().scaleOffsetEncoding;
      EXPECT_FLOAT_EQ(params.scale, 5.0f / 255.0f);
      EXPECT_EQ(params.offset, 0);
    } else {
      ASSERT_EQ(buffer.dataSize, sizeof(uint16_t));
      uint16_t bits = 0;
      std::memcpy(&bits, buffer.data, sizeof(bits));
      EXPECT_EQ(bits, spec.bits);
    }
  }
  EXPECT_EQ(static_count, 1u);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_Reciprocal_ComponentTest, ::testing::ValuesIn(kScalarSpecs),
    [](const ::testing::TestParamInfo<ScalarSpec>& i) { return std::string(i.param.name); });

// Invalid arity is rejected before tensors/nodes are emitted.
TEST(QnnUnit_Reciprocal_ValidationTest, WrongArityRejected) {
  const auto* builder = qnn::GetOpBuilder("Reciprocal");
  ASSERT_NE(builder, nullptr);
  for (const bool extra_input : {true, false}) {
    SCOPED_TRACE(extra_input);
    OpBuilderTestContext ctx;
    qnn::ModelSettings settings{};
    auto wrapper = ctx.CreateWrapper(settings);
    auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
    auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
    std::vector<OrtNodeUnitIODef> inputs{input}, outputs{output};
    if (extra_input)
      inputs.push_back(MakeMockIODef("other_input", input.type, input.shape));
    else
      outputs.push_back(MakeMockIODef("other_output", output.type, output.shape));
    auto node = MakeMockNodeUnit("Reciprocal", inputs, outputs, "reciprocal_arity", "", 13);
    const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
    EXPECT_FALSE(status.IsOK());
    EXPECT_NE(std::string(status.GetErrorMessage()).find(extra_input ? "exactly 1 input" : "exactly 1 output"), std::string::npos);
    EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
  }
}

}  // namespace test
}  // namespace onnxruntime
#endif
