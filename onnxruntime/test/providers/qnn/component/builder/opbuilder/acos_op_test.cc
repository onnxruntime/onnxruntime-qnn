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
// Accuracy, EP assignment and fallback behaviour on HTP are covered by the UnaryOp_Acos_* tests in
// simple_op_test.cc (integration tier).

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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
  return "acos_node_" + std::to_string(counter++);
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
// configuration for that op (e.g. ElementWiseAtan under BF16, or float Acos on HTP v68).
template <const char* const* RejectedOp>
Qnn_ErrorHandle_t RejectOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op) {
  return std::strcmp(op.v1.typeName, *RejectedOp) == 0 ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}
const char* const kRejectAtan = QNN_OP_ELEMENT_WISE_ATAN;
const char* const kRejectAsin = QNN_OP_ELEMENT_WISE_ASIN;
const char* const kRejectGather = QNN_OP_GATHER;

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
// The builder names tensors deterministically (utils::NodeUnitBaseName(node_unit) + suffix), so the lookup is exact.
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

// The metadata checks pass for all of these units; the backend rejects one emitted node. IsOpSupported must propagate
// that so Acos stays on CPU, rather than claiming the node and failing later in ComposeGraph.
TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_FloatBackendRejectsAtan_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectAtan>;
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "a backend rejection of ElementWiseAtan must make Acos unsupported";
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U8_BackendRejectsGather_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectGather>;
  auto status = GetAcosBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
}

TEST(QnnUnit_Acos_ComponentTest, IsOpSupported_QDQ_U16_BackendRejectsAsin_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectAsin>;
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

TEST(QnnUnit_Acos_ComponentTest, Lowering_QDQ_S8_CastIndexesTableDirectly) {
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

  // The Cast output indexes the table directly; no index-shift tensors.
  const QnnTensorWrapper* indices = FindTensor(*wrapper, unit, "_idx_cast");
  ASSERT_NE(indices, nullptr);
  EXPECT_EQ(indices->GetTensorDataType(), QNN_DATATYPE_INT_32);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_bias"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_shifted"), nullptr);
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

// ---------------------------------------------------------------------------
// LUT contents (host only). Covers what the integration tests cannot: ONNX leaves Q(NaN) undefined, so the harness
// cannot compare out-of-domain inputs against a reference. The policy is: |x| > 1 -> output zero-point.
// ---------------------------------------------------------------------------

namespace {

// The table the Acos builder emits: the shared unary builder instantiated with acos.
std::vector<uint8_t> BuildAcosLut8Bit(float in_scale, int32_t in_offset, float out_scale, int32_t out_offset,
                                      bool is_signed) {
  return BuildUnaryLut8Bit([](double x) { return std::acos(x); }, in_scale, in_offset, out_scale, out_offset,
                           is_signed);
}

// Reference for one entry: Q(acos(x)) with x dequantized in float, NaN -> zero-point.
int32_t ExpectedAcosEntry(float in_scale, int32_t in_offset, int32_t code, float out_scale, int32_t out_offset,
                          int32_t q_min, int32_t q_max) {
  const float x = in_scale * static_cast<float>(code + in_offset);
  if (!(std::abs(x) <= 1.0f)) {
    return std::clamp(-out_offset, q_min, q_max);
  }
  const double q = std::nearbyint(std::acos(static_cast<double>(x)) / static_cast<double>(out_scale)) - out_offset;
  return static_cast<int32_t>(std::clamp(q, static_cast<double>(q_min), static_cast<double>(q_max)));
}

constexpr float kPiF = 3.14159265358979323846f;

}  // namespace

TEST(QnnUnit_Acos_ComponentTest, Lut_U8_OutOfDomainEntriesAreOutputZeroPoint) {
  // Input encoding spans [-1.28, 1.27], so both ends are out of domain. Output zero-point is 5.
  const float in_scale = 0.01f, out_scale = kPiF / 250.0f;
  const int32_t in_offset = -128, out_offset = -5;
  const auto table = BuildAcosLut8Bit(in_scale, in_offset, out_scale, out_offset, /*is_signed=*/false);
  ASSERT_EQ(table.size(), 256u);

  size_t out_of_domain = 0, in_domain = 0;
  for (int32_t code = 0; code < 256; ++code) {
    const float x = in_scale * static_cast<float>(code + in_offset);
    const int32_t expected = ExpectedAcosEntry(in_scale, in_offset, code, out_scale, out_offset, 0, 255);
    EXPECT_EQ(table[code], expected) << "code " << code << " (x = " << x << ")";
    if (std::abs(x) > 1.0f) {
      ++out_of_domain;
      EXPECT_EQ(table[code], 5) << "out-of-domain code " << code << " must map to the output zero-point";
    } else {
      ++in_domain;
    }
  }
  EXPECT_GT(out_of_domain, 0u);
  EXPECT_GT(in_domain, 0u);
}

TEST(QnnUnit_Acos_ComponentTest, Lut_U8_EndpointMinusOneIsPi) {
  // Regression: range [-1, 0] has scale 1/255 and zero-point 255. Dequantizing code 0 in double gives x = -1.0000001,
  // which is out of domain, so acos(-1) = pi was lost and the entry became the zero-point (0).
  const float in_scale = 1.0f / 255.0f, out_scale = kPiF / 255.0f;
  const auto table = BuildAcosLut8Bit(in_scale, /*in_offset=*/-255, out_scale, /*out_offset=*/0, /*is_signed=*/false);
  EXPECT_EQ(table[0], 255) << "acos(-1) = pi must map to the top output code";
  // Code 255 dequantizes to x = 0, acos(0) = pi/2 -> about half scale (127.5; the tie depends on float rounding).
  EXPECT_NEAR(static_cast<int>(table[255]), 127.5, 1.0);
}

TEST(QnnUnit_Acos_ComponentTest, Lut_S8_IndexedByBiasedCode) {
  // Signed codes -128..127 are stored at index code + 128. Output zero-point is -100 (offset 100).
  const float in_scale = 0.01f, out_scale = kPiF / 200.0f;
  const int32_t in_offset = 0, out_offset = 100;
  const auto table = BuildAcosLut8Bit(in_scale, in_offset, out_scale, out_offset, /*is_signed=*/true);
  ASSERT_EQ(table.size(), 256u);

  for (int32_t code = -128; code < 128; ++code) {
    const int32_t expected = ExpectedAcosEntry(in_scale, in_offset, code, out_scale, out_offset, -128, 127);
    EXPECT_EQ(static_cast<int8_t>(table[code + 128]), expected) << "code " << code;
  }
  // x = -1.28 (code -128) is out of domain: output zero-point = -offset = -100.
  EXPECT_EQ(static_cast<int8_t>(table[0]), -100);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
