// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component-level unit tests for AcosOpBuilder.
//
//   QnnUnit_Acos_ComponentTest â€” AcosOpBuilder white-box tests, no device and no QNN backend session:
//                                 * IsOpSupported accept / reject matrix (backend, rank, dtype, quantization)
//                                 * lowering structure: which QNN tensors each path creates, driven through
//                                   AddToModelBuilder(do_op_validation=false)
//
// Accuracy, EP assignment and fallback behaviour on HTP are covered by acos_op_test.cc (integration tier).

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

using namespace onnxruntime;
using namespace onnxruntime::qnn;

namespace onnxruntime {
namespace test {

namespace {

const std::vector<int64_t> kShape4{1, 3, 4, 4};

std::string NextNodeName() {
  static int counter = 0;
  return "acos_node_" + std::to_string(counter++);
}

std::unique_ptr<QnnModelWrapper> MakeWrapper(OpBuilderTestContext& ctx,
                                             QnnBackendType backend_type = QnnBackendType::HTP) {
  ModelSettings settings{};
  return ctx.CreateWrapper(settings, backend_type);
}

// Float (non-QDQ) node unit of the given input and output types.
MockNodeUnit MakeFloatUnit(ONNXTensorElementDataType in_type, ONNXTensorElementDataType out_type,
                           const std::vector<int64_t>& shape) {
  auto input = MakeMockIODef("x", in_type, shape);
  auto output = MakeMockIODef("y", out_type, shape);
  return MakeMockNodeUnit("Acos", {input}, {output}, NextNodeName(), "", 13);
}

struct QuantSpec {
  ONNXTensorElementDataType type;
  bool per_channel = false;
};

// QDQ node unit (DQ -> Acos -> Q) with per-tensor or per-channel encodings on both sides.
// Registers scale / zero-point initializers in g_mock_init_reg, so the caller must call
// SetupMockInitRegistryStubs(ctx) before creating the wrapper.
MockNodeUnit MakeQdqUnit(const QuantSpec& in, const QuantSpec& out, const std::vector<int64_t>& shape) {
  auto add_params = [](const std::string& prefix, const QuantSpec& q, const OrtValueInfo*& scale,
                       const OrtValueInfo*& zp) {
    if (q.per_channel) {
      scale = g_mock_init_reg.AddTensorFloat(prefix + "_scale", {3}, {0.01f, 0.02f, 0.03f});
      zp = g_mock_init_reg.AddTensorUint8(prefix + "_zp", {3}, {0, 0, 0});
      return;
    }
    scale = g_mock_init_reg.AddScalarFloat(prefix + "_scale", 0.01f);
    switch (q.type) {
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        zp = g_mock_init_reg.AddScalarInt8(prefix + "_zp", 0);
        break;
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
        zp = g_mock_init_reg.AddScalarUint16(prefix + "_zp", 0);
        break;
      default:
        zp = g_mock_init_reg.AddScalarUint8(prefix + "_zp", 0);
        break;
    }
  };

  const OrtValueInfo *in_scale = nullptr, *in_zp = nullptr, *out_scale = nullptr, *out_zp = nullptr;
  add_params("in", in, in_scale, in_zp);
  add_params("out", out, out_scale, out_zp);

  const std::optional<int64_t> in_axis = in.per_channel ? std::optional<int64_t>(1) : std::nullopt;
  const std::optional<int64_t> out_axis = out.per_channel ? std::optional<int64_t>(1) : std::nullopt;
  auto input = MakeMockQDQIODef("x", in.type, shape, in_scale, in_zp, in_axis);
  auto output = MakeMockQDQIODef("y", out.type, shape, out_scale, out_zp, out_axis);
  return MakeMockQDQNodeUnit("Acos", {input}, {output}, NextNodeName(), "", 13);
}

const IOpBuilder& GetAcosBuilder() {
  const IOpBuilder* builder = GetOpBuilder("Acos");
  EXPECT_NE(builder, nullptr);
  return *builder;
}

// Finds the tensor the builder named `<node name><suffix>`. Returns nullptr when absent.
// Node names are unique per test because UniqueNameGenerator is process-global and appends a counter on reuse.
const QnnTensorWrapper* FindTensor(const QnnModelWrapper& wrapper, const MockNodeUnit& unit,
                                   const std::string& suffix) {
  const auto& tensors = wrapper.GetModelTensorsMap();
  auto it = tensors.find(unit.Get().Name() + suffix);
  return it == tensors.end() ? nullptr : &it->second;
}

}  // namespace
// ---------------------------------------------------------------------------
// IsOpSupported â€” accept
// ---------------------------------------------------------------------------

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_FP32_Rank4_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_FP16_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_FP32_Rank1_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U8_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_S8_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U16_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

// ---------------------------------------------------------------------------
// IsOpSupported â€” reject
// ---------------------------------------------------------------------------

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_CpuBackend_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx, QnnBackendType::CPU);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Only the HTP backend is claimed";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_Rank5_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            {1, 2, 3, 4, 5});
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "HTP Atan / SquareRoot / Asin support rank <= 4 only";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_UnsupportedDtypes_Unsupported) {
  for (auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16}) {
    OpBuilderTestContext ctx;
    auto wrapper = MakeWrapper(ctx);
    auto unit = MakeFloatUnit(type, type, kShape4);
    auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
    EXPECT_FALSE(status.IsOK()) << "dtype " << static_cast<int>(type) << " must fall back to CPU";
  }
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_FloatInputDtypeMismatch_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Input and output data types must match";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U8ToU16Mismatch_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Mixed-width QDQ unit must fall back to CPU";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U8_PerChannelInput_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, /*per_channel=*/true},
                          {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Per-channel input must fall back to CPU";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U8_PerChannelOutput_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8},
                          {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, /*per_channel=*/true}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Per-channel output must fall back to CPU";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_Rank5_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8},
                          {1, 2, 3, 4, 5});
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_TwoInputs_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto a = MakeMockIODef("a", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto b = MakeMockIODef("b", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto output = MakeMockIODef("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto unit = MakeMockNodeUnit("Acos", {a, b}, {output}, NextNodeName(), "", 13);
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
}

// ---------------------------------------------------------------------------
// Lowering structure, via AddToModelBuilder(do_op_validation=false).
// Each path must create exactly the tensors its decomposition needs.
// ---------------------------------------------------------------------------

TEST(QnnUnit_Acos_ComponentTest, Lowering_FP32_UsesAtanChain) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetAcosBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  for (const char* fragment : {"_one", "_two", "_one_minus_x", "_one_plus_x", "_ratio", "_sqrt", "_atan"}) {
    EXPECT_NE(FindTensor(*wrapper, unit, fragment), nullptr) << "missing intermediate tensor " << fragment;
  }
  EXPECT_EQ(FindTensor(*wrapper, unit, "_lut"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_half_pi"), nullptr);

  const QnnTensorWrapper* one = FindTensor(*wrapper, unit, "_one");
  ASSERT_NE(one, nullptr);
  EXPECT_EQ(one->GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(one->GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
}

TEST(QnnUnit_Acos_ComponentTest, Lowering_FP16_ConstantsAreFp16) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetAcosBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* two = FindTensor(*wrapper, unit, "_two");
  ASSERT_NE(two, nullptr);
  EXPECT_EQ(two->GetTensorDataType(), QNN_DATATYPE_FLOAT_16);
  const QnnTensorWrapper* sqrt_out = FindTensor(*wrapper, unit, "_sqrt");
  ASSERT_NE(sqrt_out, nullptr);
  EXPECT_EQ(sqrt_out->GetTensorDataType(), QNN_DATATYPE_FLOAT_16);
}

TEST(QnnUnit_Acos_ComponentTest, Lowering_QDQ_U8_UsesCastAndGatherLut) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* lut = FindTensor(*wrapper, unit, "_lut");
  ASSERT_NE(lut, nullptr);
  EXPECT_EQ(lut->GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(lut->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(lut->GetTensorDims(), std::vector<uint32_t>{256});

  const QnnTensorWrapper* indices = FindTensor(*wrapper, unit, "_idx_cast");
  ASSERT_NE(indices, nullptr);
  EXPECT_EQ(indices->GetTensorDataType(), QNN_DATATYPE_INT_32);

  // Unsigned input needs no index shift, and no float-chain or Asin tensors.
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_bias"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_atan"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_asin"), nullptr);
}

TEST(QnnUnit_Acos_ComponentTest, Lowering_QDQ_S8_AddsIndexShift) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* lut = FindTensor(*wrapper, unit, "_lut");
  ASSERT_NE(lut, nullptr);
  EXPECT_EQ(lut->GetTensorDataType(), QNN_DATATYPE_SFIXED_POINT_8);
  EXPECT_EQ(lut->GetTensorDims(), std::vector<uint32_t>{256});

  // Signed codes are shifted by +128 into [0, 255] before the Gather.
  const QnnTensorWrapper* bias = FindTensor(*wrapper, unit, "_idx_bias");
  ASSERT_NE(bias, nullptr);
  EXPECT_EQ(bias->GetTensorDataType(), QNN_DATATYPE_INT_32);
  const QnnTensorWrapper* shifted = FindTensor(*wrapper, unit, "_idx_shifted");
  ASSERT_NE(shifted, nullptr);
  EXPECT_EQ(shifted->GetTensorDataType(), QNN_DATATYPE_INT_32);
}

TEST(QnnUnit_Acos_ComponentTest, Lowering_QDQ_U16_UsesAsinAndSubtract) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcosBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* asin_out = FindTensor(*wrapper, unit, "_asin");
  ASSERT_NE(asin_out, nullptr);
  EXPECT_EQ(asin_out->GetTensorType(), QNN_TENSOR_TYPE_NATIVE);
  EXPECT_EQ(asin_out->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_16);

  const QnnTensorWrapper* half_pi = FindTensor(*wrapper, unit, "_half_pi");
  ASSERT_NE(half_pi, nullptr);
  EXPECT_EQ(half_pi->GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(half_pi->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_16);

  EXPECT_EQ(FindTensor(*wrapper, unit, "_lut"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_atan"), nullptr);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
