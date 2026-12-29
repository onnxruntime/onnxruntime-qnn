// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component-level unit tests for CeluOpBuilder.
//
//   QnnUnit_Celu_ComponentTest - CeluOpBuilder white-box tests, no device and no QNN backend session:
//                                * IsOpSupported accept / reject matrix (backend, rank, dtype, alpha, quantization)
//                                * lowering structure: which QNN tensors each path creates, driven through
//                                  AddToModelBuilder(do_op_validation=false)
//                                * lookup-table contents for the 8-bit QDQ path
//
// Accuracy, EP assignment and fallback behaviour on HTP are covered by the UnaryOp_Celu_* tests in
// simple_op_test.cc (integration tier).

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/unary_lut.h"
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
  return "celu_node_" + std::to_string(counter++);
}

// Backend validation that accepts every emitted node. IsOpSupported validates the whole decomposition, so every
// wrapper needs a validator; the tests below that exercise the reject path replace it.
Qnn_ErrorHandle_t AcceptAllOps(Qnn_BackendHandle_t, Qnn_OpConfig_t) { return QNN_SUCCESS; }

std::unique_ptr<QnnModelWrapper> MakeWrapper(OpBuilderTestContext& ctx,
                                             QnnBackendType backend_type = QnnBackendType::HTP) {
  ctx.qnn_interface.backendValidateOpConfig = AcceptAllOps;
  ModelSettings settings{};
  return ctx.CreateWrapper(settings, backend_type);
}

// Backend validation that rejects any node whose QNN op type matches `RejectedOp`, like a backend without a
// configuration for that op (e.g. Elu without a configuration for the dtype).
template <const char* const* RejectedOp>
Qnn_ErrorHandle_t RejectOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op) {
  return std::strcmp(op.v1.typeName, *RejectedOp) == 0 ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}
const char* const kRejectElu = QNN_OP_ELU;
const char* const kRejectGather = QNN_OP_GATHER;

// An explicit alpha attribute is added only when a value is given; otherwise the ONNX default of 1.0 applies.
std::vector<FakeOpAttr> AlphaAttrs(std::optional<float> alpha) {
  std::vector<FakeOpAttr> attrs;
  if (alpha.has_value()) attrs.push_back(FakeOpAttr::MakeFloat("alpha", *alpha));
  return attrs;
}

// Float (non-QDQ) node unit of the given input and output types.
MockNodeUnit MakeFloatUnit(ONNXTensorElementDataType in_type, ONNXTensorElementDataType out_type,
                           const std::vector<int64_t>& shape, std::optional<float> alpha = std::nullopt) {
  auto input = MakeMockIODef("x", in_type, shape);
  auto output = MakeMockIODef("y", out_type, shape);
  return MakeMockNodeUnit("Celu", {input}, {output}, NextNodeName(), "", 12, 0, AlphaAttrs(alpha));
}

struct QuantSpec {
  ONNXTensorElementDataType type;
  bool per_channel = false;
};

// QDQ node unit (DQ -> Celu -> Q) with per-tensor or per-channel encodings on both sides.
// Registers scale / zero-point initializers in g_mock_init_reg, so the caller must call
// SetupMockInitRegistryStubs(ctx) before creating the wrapper.
MockNodeUnit MakeQdqUnit(const QuantSpec& in, const QuantSpec& out, const std::vector<int64_t>& shape,
                         std::optional<float> alpha = std::nullopt) {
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
  return MakeMockQDQNodeUnit("Celu", {input}, {output}, NextNodeName(), "", 12, 0, AlphaAttrs(alpha));
}

const IOpBuilder& GetCeluBuilder() {
  const IOpBuilder* builder = GetOpBuilder("Celu");
  EXPECT_NE(builder, nullptr);
  return *builder;
}

// Finds the tensor the builder named `<node name><suffix>`. Returns nullptr when absent.
// The builder names tensors deterministically (utils::NodeUnitBaseName(node_unit) + suffix), so the lookup is exact.
const QnnTensorWrapper* FindTensor(const QnnModelWrapper& wrapper, const MockNodeUnit& unit,
                                   const std::string& suffix) {
  const auto& tensors = wrapper.GetModelTensorsMap();
  auto it = tensors.find(unit.Get().Name() + suffix);
  return it == tensors.end() ? nullptr : &it->second;
}

bool IsSupported(const MockNodeUnit& unit, OpBuilderTestContext& ctx, QnnModelWrapper& wrapper) {
  return GetCeluBuilder().IsOpSupported(wrapper, unit, ctx.ort_logger).IsOK();
}

}  // namespace

// ---------------------------------------------------------------------------
// IsOpSupported - accept
// ---------------------------------------------------------------------------

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FP32_Rank4_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetCeluBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FP16_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetCeluBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FP32_Rank1_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  auto status = GetCeluBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FP32_AlphaInRange_Succeeds) {
  for (float alpha : {0.5f, 2.0f, 6.103515625e-05f, 16384.0f}) {
    OpBuilderTestContext ctx;
    auto wrapper = MakeWrapper(ctx);
    auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4,
                              alpha);
    EXPECT_TRUE(IsSupported(unit, ctx, *wrapper)) << "alpha " << alpha;
  }
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U8_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetCeluBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_S8_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetCeluBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

// The float alpha range does not apply to the table, which bakes alpha in with FP64 arithmetic.
TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U8_AlphaOutsideFloatRange_Succeeds) {
  for (float alpha : {1.0e-6f, 1.0e6f}) {
    g_mock_init_reg.clear();
    OpBuilderTestContext ctx;
    auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4,
                            alpha);
    SetupMockInitRegistryStubs(ctx);
    auto wrapper = MakeWrapper(ctx);
    EXPECT_TRUE(IsSupported(unit, ctx, *wrapper)) << "alpha " << alpha;
  }
}

// ---------------------------------------------------------------------------
// IsOpSupported - reject
// ---------------------------------------------------------------------------

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_CpuBackend_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx, QnnBackendType::CPU);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "Only the HTP backend is claimed";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_NonPositiveOrNonFiniteAlpha_Unsupported) {
  for (float alpha : {0.0f, -1.0f, -0.5f, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity()}) {
    OpBuilderTestContext ctx;
    auto wrapper = MakeWrapper(ctx);
    auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4,
                              alpha);
    EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "alpha " << alpha << " must fall back to CPU";
  }
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_NonPositiveAlpha_Unsupported) {
  for (float alpha : {0.0f, -1.0f}) {
    g_mock_init_reg.clear();
    OpBuilderTestContext ctx;
    auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4,
                            alpha);
    SetupMockInitRegistryStubs(ctx);
    auto wrapper = MakeWrapper(ctx);
    EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "alpha " << alpha;
  }
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FloatAlphaOutsideFp16NormalRange_Unsupported) {
  for (float alpha : {1.0e-5f, 3.0e-5f, 32768.0f, 1.0e6f}) {
    OpBuilderTestContext ctx;
    auto wrapper = MakeWrapper(ctx);
    auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4,
                              alpha);
    EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "alpha " << alpha << " or 1/alpha is not a normal FP16 value";
  }
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U16_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "16-bit QDQ has no lowering; it must fall back to CPU";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_Rank5_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            {1, 2, 3, 4, 5});
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "the shared unary lowerings support rank <= 4 only";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_UnsupportedDtypes_Unsupported) {
  for (auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16}) {
    OpBuilderTestContext ctx;
    auto wrapper = MakeWrapper(ctx);
    auto unit = MakeFloatUnit(type, type, kShape4);
    EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "dtype " << static_cast<int>(type) << " must fall back to CPU";
  }
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FloatInputDtypeMismatch_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "Input and output data types must match";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U8ToU16Mismatch_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "Mixed-width QDQ unit must fall back to CPU";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U8_PerChannelInput_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, /*per_channel=*/true},
                          {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "Per-channel input must fall back to CPU";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U8_PerChannelOutput_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8},
                          {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, /*per_channel=*/true}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "Per-channel output must fall back to CPU";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_Rank5_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8},
                          {1, 2, 3, 4, 5});
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper));
}

// The metadata checks pass for all of these units; the backend rejects one emitted node. IsOpSupported must propagate
// that so Celu stays on CPU, rather than claiming the node and failing later in ComposeGraph.
TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_FloatBackendRejectsElu_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectElu>;
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper)) << "a backend rejection of Elu must make Celu unsupported";
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_QDQ_U8_BackendRejectsGather_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectGather>;
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper));
}

TEST(QnnUnit_Celu_ComponentTest, IsOpSupported_TwoInputs_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto a = MakeMockIODef("a", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto b = MakeMockIODef("b", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto output = MakeMockIODef("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto unit = MakeMockNodeUnit("Celu", {a, b}, {output}, NextNodeName(), "", 12);
  EXPECT_FALSE(IsSupported(unit, ctx, *wrapper));
}

// ---------------------------------------------------------------------------
// Lowering structure, via AddToModelBuilder(do_op_validation=false).
// Each path must create exactly the tensors its decomposition needs.
// ---------------------------------------------------------------------------

TEST(QnnUnit_Celu_ComponentTest, Lowering_FP32_ClampsBeforeElu) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4, 2.0f);
  auto status = GetCeluBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  for (const char* fragment : {"_zero", "_inv_alpha", "_alpha", "_pos", "_neg", "_scaled", "_elu", "_neg_part"}) {
    EXPECT_NE(FindTensor(*wrapper, unit, fragment), nullptr) << "missing tensor " << fragment;
  }
  EXPECT_EQ(FindTensor(*wrapper, unit, "_lut"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_cast"), nullptr);

  // The constants are static scalars in the input dtype.
  for (const char* fragment : {"_zero", "_inv_alpha", "_alpha"}) {
    const QnnTensorWrapper* constant = FindTensor(*wrapper, unit, fragment);
    ASSERT_NE(constant, nullptr) << fragment;
    EXPECT_EQ(constant->GetTensorType(), QNN_TENSOR_TYPE_STATIC) << fragment;
    EXPECT_EQ(constant->GetTensorDataType(), QNN_DATATYPE_FLOAT_32) << fragment;
  }

  // The intermediates are native tensors with the input shape.
  for (const char* fragment : {"_pos", "_neg", "_scaled", "_elu", "_neg_part"}) {
    const QnnTensorWrapper* tensor = FindTensor(*wrapper, unit, fragment);
    ASSERT_NE(tensor, nullptr) << fragment;
    EXPECT_EQ(tensor->GetTensorType(), QNN_TENSOR_TYPE_NATIVE) << fragment;
    EXPECT_EQ(tensor->GetTensorDims(), std::vector<uint32_t>(kShape4.begin(), kShape4.end())) << fragment;
  }
}

TEST(QnnUnit_Celu_ComponentTest, Lowering_FP16_ConstantsAreFp16) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetCeluBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  for (const char* fragment : {"_zero", "_inv_alpha", "_alpha", "_scaled", "_elu"}) {
    const QnnTensorWrapper* tensor = FindTensor(*wrapper, unit, fragment);
    ASSERT_NE(tensor, nullptr) << fragment;
    EXPECT_EQ(tensor->GetTensorDataType(), QNN_DATATYPE_FLOAT_16) << fragment;
  }
}

TEST(QnnUnit_Celu_ComponentTest, Lowering_QDQ_U8_UsesCastAndGatherLut) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetCeluBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* lut = FindTensor(*wrapper, unit, "_lut");
  ASSERT_NE(lut, nullptr);
  EXPECT_EQ(lut->GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(lut->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(lut->GetTensorDims(), std::vector<uint32_t>{256});

  const QnnTensorWrapper* indices = FindTensor(*wrapper, unit, "_idx_cast");
  ASSERT_NE(indices, nullptr);
  EXPECT_EQ(indices->GetTensorDataType(), QNN_DATATYPE_INT_32);

  // The quantized path creates none of the float-chain tensors.
  EXPECT_EQ(FindTensor(*wrapper, unit, "_elu"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_inv_alpha"), nullptr);
}

TEST(QnnUnit_Celu_ComponentTest, Lowering_QDQ_S8_CastIndexesTableDirectly) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetCeluBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* lut = FindTensor(*wrapper, unit, "_lut");
  ASSERT_NE(lut, nullptr);
  EXPECT_EQ(lut->GetTensorDataType(), QNN_DATATYPE_SFIXED_POINT_8);
  EXPECT_EQ(lut->GetTensorDims(), std::vector<uint32_t>{256});

  // The Cast output indexes the table directly; no index-shift tensors.
  const QnnTensorWrapper* indices = FindTensor(*wrapper, unit, "_idx_cast");
  ASSERT_NE(indices, nullptr);
  EXPECT_EQ(indices->GetTensorDataType(), QNN_DATATYPE_INT_32);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_bias"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_shifted"), nullptr);
}

// ---------------------------------------------------------------------------
// LUT contents (host only). Celu is defined on all reals, so every code maps to a finite entry.
// ---------------------------------------------------------------------------

namespace {

// The table the Celu builder emits: the shared unary builder instantiated with celu.
std::vector<uint8_t> BuildCeluLut8Bit(double alpha, float in_scale, int32_t in_offset, float out_scale,
                                      int32_t out_offset, bool is_signed) {
  return BuildUnaryLut8Bit([alpha](double x) { return x >= 0.0 ? x : alpha * std::expm1(x / alpha); }, in_scale,
                           in_offset, out_scale, out_offset, is_signed);
}

// Reference for one entry: Q(celu(x)) with x dequantized in float, computed from the ONNX definition.
int32_t ExpectedCeluEntry(double alpha, float in_scale, int32_t in_offset, int32_t code, float out_scale,
                          int32_t out_offset, int32_t q_min, int32_t q_max) {
  const double x = static_cast<double>(in_scale * static_cast<float>(code + in_offset));
  const double y = std::max(0.0, x) + std::min(0.0, alpha * (std::exp(x / alpha) - 1.0));
  const double q = std::nearbyint(y / static_cast<double>(out_scale)) - out_offset;
  return static_cast<int32_t>(std::clamp(q, static_cast<double>(q_min), static_cast<double>(q_max)));
}

}  // namespace

TEST(QnnUnit_Celu_ComponentTest, Lut_U8_MatchesReferenceForAllCodes) {
  // Input spans [-1.28, 1.27] and output spans [-1.28, 1.27] plus a zero-point shift.
  const float in_scale = 0.01f, out_scale = 0.01f;
  const int32_t in_offset = -128, out_offset = -128;
  for (double alpha : {0.5, 1.0, 2.0}) {
    const auto table = BuildCeluLut8Bit(alpha, in_scale, in_offset, out_scale, out_offset, /*is_signed=*/false);
    ASSERT_EQ(table.size(), 256u);

    for (int32_t code = 0; code < 256; ++code) {
      const int32_t expected = ExpectedCeluEntry(alpha, in_scale, in_offset, code, out_scale, out_offset, 0, 255);
      EXPECT_NEAR(table[code], expected, 1) << "alpha " << alpha << " code " << code;
    }
  }
}

TEST(QnnUnit_Celu_ComponentTest, Lut_U8_PositiveSideIsIdentityAndNegativeSideSaturatesAtMinusAlpha) {
  // Zero-point 128 and scale 0.01 on both sides: x >= 0 maps to the same code, and large negative x approaches -alpha.
  const double alpha = 0.5;
  const auto table = BuildCeluLut8Bit(alpha, 0.01f, /*in_offset=*/-128, 0.01f, /*out_offset=*/-128,
                                      /*is_signed=*/false);
  for (int32_t k = 0; k < 128; ++k) {
    EXPECT_EQ(table[128 + k], 128 + k) << "k " << k;
  }
  EXPECT_EQ(table[128], 128);

  // celu(-1.28) with alpha 0.5 is 0.5 * (exp(-2.56) - 1) = -0.4616, which is 46 steps below the zero-point.
  EXPECT_NEAR(table[0], 128 - 46, 1);
}

TEST(QnnUnit_Celu_ComponentTest, Lut_S8_IndexedByBiasedCode) {
  // Signed codes -128..127 are stored at index code + 128.
  const float in_scale = 0.01f, out_scale = 0.01f;
  const int32_t in_offset = 20, out_offset = -10;
  for (double alpha : {0.5, 2.0}) {
    const auto table = BuildCeluLut8Bit(alpha, in_scale, in_offset, out_scale, out_offset, /*is_signed=*/true);
    ASSERT_EQ(table.size(), 256u);

    for (int32_t code = -128; code < 128; ++code) {
      const int32_t expected = ExpectedCeluEntry(alpha, in_scale, in_offset, code, out_scale, out_offset, -128, 127);
      EXPECT_NEAR(static_cast<int8_t>(table[code + 128]), expected, 1) << "alpha " << alpha << " code " << code;
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
