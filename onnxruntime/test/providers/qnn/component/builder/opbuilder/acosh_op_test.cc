// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component-level unit tests for AcoshOpBuilder.
//
//   QnnUnit_Acosh_ComponentTest - AcoshOpBuilder white-box tests, no device and no QNN backend session:
//                                 * IsOpSupported accept / reject matrix (backend, rank, dtype, quantization)
//                                 * lowering structure: which QNN tensors each path creates, driven through
//                                   AddToModelBuilder(do_op_validation=false)
//
// Accuracy, EP assignment and fallback behaviour on HTP are covered by the UnaryOp_Acosh_* tests in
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
  return "acosh_node_" + std::to_string(counter++);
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
// configuration for that op (e.g. ElementWiseSquareRoot or ElementWiseLog without a configuration for the dtype).
template <const char* const* RejectedOp>
Qnn_ErrorHandle_t RejectOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op) {
  return std::strcmp(op.v1.typeName, *RejectedOp) == 0 ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}
const char* const kRejectSqrt = QNN_OP_ELEMENT_WISE_SQUARE_ROOT;
const char* const kRejectGather = QNN_OP_GATHER;
const char* const kRejectSelect = QNN_OP_ELEMENT_WISE_SELECT;

// Float (non-QDQ) node unit of the given input and output types.
MockNodeUnit MakeFloatUnit(ONNXTensorElementDataType in_type, ONNXTensorElementDataType out_type,
                           const std::vector<int64_t>& shape) {
  auto input = MakeMockIODef("x", in_type, shape);
  auto output = MakeMockIODef("y", out_type, shape);
  return MakeMockNodeUnit("Acosh", {input}, {output}, NextNodeName(), "", 13);
}

struct QuantSpec {
  ONNXTensorElementDataType type;
  bool per_channel = false;
};

// QDQ node unit (DQ -> Acosh -> Q) with per-tensor or per-channel encodings on both sides.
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
  return MakeMockQDQNodeUnit("Acosh", {input}, {output}, NextNodeName(), "", 13);
}

const IOpBuilder& GetAcoshBuilder() {
  const IOpBuilder* builder = GetOpBuilder("Acosh");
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
// IsOpSupported - accept
// ---------------------------------------------------------------------------

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_FP32_Rank4_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_FP16_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_FP32_Rank1_Succeeds) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_U8_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_S8_PerTensor_Succeeds) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

// ---------------------------------------------------------------------------
// IsOpSupported - reject
// ---------------------------------------------------------------------------

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_CpuBackend_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx, QnnBackendType::CPU);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Only the HTP backend is claimed";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_U16_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "16-bit QDQ has no lowering; it must fall back to CPU";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_Rank5_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            {1, 2, 3, 4, 5});
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "HTP SquareRoot / Log support rank <= 4 only";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_UnsupportedDtypes_Unsupported) {
  for (auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16}) {
    OpBuilderTestContext ctx;
    auto wrapper = MakeWrapper(ctx);
    auto unit = MakeFloatUnit(type, type, kShape4);
    auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
    EXPECT_FALSE(status.IsOK()) << "dtype " << static_cast<int>(type) << " must fall back to CPU";
  }
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_FloatInputDtypeMismatch_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Input and output data types must match";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_U8ToU16Mismatch_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Mixed-width QDQ unit must fall back to CPU";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_U8_PerChannelInput_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, /*per_channel=*/true},
                          {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Per-channel input must fall back to CPU";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_U8_PerChannelOutput_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8},
                          {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, /*per_channel=*/true}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "Per-channel output must fall back to CPU";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_Rank5_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8},
                          {1, 2, 3, 4, 5});
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
}

// The metadata checks pass for all of these units; the backend rejects one emitted node. IsOpSupported must propagate
// that so Acosh stays on CPU, rather than claiming the node and failing later in ComposeGraph.
TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_FloatBackendRejectsSqrt_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectSqrt>;
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "a backend rejection of ElementWiseSquareRoot must make Acosh unsupported";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_FloatBackendRejectsSelect_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectSelect>;
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8});
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "a backend rejection of ElementWiseSelect must make Acosh unsupported";
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_QDQ_U8_BackendRejectsGather_Unsupported) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  ctx.qnn_interface.backendValidateOpConfig = RejectOp<&kRejectGather>;
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
}

TEST(QnnUnit_Acosh_ComponentTest, IsOpSupported_TwoInputs_Unsupported) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto a = MakeMockIODef("a", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto b = MakeMockIODef("b", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto output = MakeMockIODef("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto unit = MakeMockNodeUnit("Acosh", {a, b}, {output}, NextNodeName(), "", 13);
  auto status = GetAcoshBuilder().IsOpSupported(*wrapper, unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK());
}

// ---------------------------------------------------------------------------
// Lowering structure, via AddToModelBuilder(do_op_validation=false).
// Each path must create exactly the tensors its decomposition needs.
// ---------------------------------------------------------------------------

TEST(QnnUnit_Acosh_ComponentTest, Lowering_FP32_UsesSqrtLogChainWithLargeBranch) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kShape4);
  auto status = GetAcoshBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  for (const char* fragment : {"_one", "_x_minus_one", "_x_plus_one", "_sqrt_minus", "_sqrt_plus", "_product", "_sum",
                               "_log_mid", "_ln2", "_c_large", "_log_x", "_log_large", "_is_large"}) {
    EXPECT_NE(FindTensor(*wrapper, unit, fragment), nullptr) << "missing intermediate tensor " << fragment;
  }

  // The comparison result feeding Select is BOOL_8.
  const QnnTensorWrapper* mask = FindTensor(*wrapper, unit, "_is_large");
  ASSERT_NE(mask, nullptr);
  EXPECT_EQ(mask->GetTensorDataType(), QNN_DATATYPE_BOOL_8);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_lut"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_cast"), nullptr);

  const QnnTensorWrapper* one = FindTensor(*wrapper, unit, "_one");
  ASSERT_NE(one, nullptr);
  EXPECT_EQ(one->GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(one->GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
}

TEST(QnnUnit_Acosh_ComponentTest, Lowering_FP16_ConstantsAreFp16) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeWrapper(ctx);
  auto unit = MakeFloatUnit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, kShape4);
  auto status = GetAcoshBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* one = FindTensor(*wrapper, unit, "_one");
  ASSERT_NE(one, nullptr);
  EXPECT_EQ(one->GetTensorDataType(), QNN_DATATYPE_FLOAT_16);
  for (const char* fragment : {"_ln2", "_c_large", "_sqrt_plus", "_log_large"}) {
    const QnnTensorWrapper* tensor = FindTensor(*wrapper, unit, fragment);
    ASSERT_NE(tensor, nullptr) << fragment;
    EXPECT_EQ(tensor->GetTensorDataType(), QNN_DATATYPE_FLOAT_16) << fragment;
  }
}

TEST(QnnUnit_Acosh_ComponentTest, Lowering_QDQ_U8_UsesCastAndGatherLut) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const QnnTensorWrapper* lut = FindTensor(*wrapper, unit, "_lut");
  ASSERT_NE(lut, nullptr);
  EXPECT_EQ(lut->GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(lut->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(lut->GetTensorDims(), std::vector<uint32_t>{256});

  const QnnTensorWrapper* indices = FindTensor(*wrapper, unit, "_idx_cast");
  ASSERT_NE(indices, nullptr);
  EXPECT_EQ(indices->GetTensorDataType(), QNN_DATATYPE_INT_32);

  // Unsigned input needs no index shift and no float-chain tensors.
  EXPECT_EQ(FindTensor(*wrapper, unit, "_idx_bias"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_sum"), nullptr);
  EXPECT_EQ(FindTensor(*wrapper, unit, "_product"), nullptr);
}

TEST(QnnUnit_Acosh_ComponentTest, Lowering_QDQ_S8_CastIndexesTableDirectly) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto unit = MakeQdqUnit({ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8}, kShape4);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeWrapper(ctx);
  auto status = GetAcoshBuilder().AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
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
// LUT contents (host only). Covers what the integration tests cannot: ONNX leaves Q(NaN) undefined, so the harness
// cannot compare out-of-domain inputs against a reference. The policy is: x < 1 -> output zero-point.
// ---------------------------------------------------------------------------

namespace {

// The table the Acosh builder emits: the shared unary builder instantiated with acosh.
std::vector<uint8_t> BuildAcoshLut8Bit(float in_scale, int32_t in_offset, float out_scale, int32_t out_offset,
                                       bool is_signed) {
  return BuildUnaryLut8Bit([](double x) { return std::acosh(x); }, in_scale, in_offset, out_scale, out_offset,
                           is_signed);
}

// Reference for one entry: Q(acosh(x)) with x dequantized in float, NaN (x < 1) -> zero-point.
int32_t ExpectedAcoshEntry(float in_scale, int32_t in_offset, int32_t code, float out_scale, int32_t out_offset,
                           int32_t q_min, int32_t q_max) {
  const float x = in_scale * static_cast<float>(code + in_offset);
  if (!(x >= 1.0f)) {
    return std::clamp(-out_offset, q_min, q_max);
  }
  const double q = std::nearbyint(std::acosh(static_cast<double>(x)) / static_cast<double>(out_scale)) - out_offset;
  return static_cast<int32_t>(std::clamp(q, static_cast<double>(q_min), static_cast<double>(q_max)));
}

}  // namespace

TEST(QnnUnit_Acosh_ComponentTest, Lut_U8_OutOfDomainEntriesAreOutputZeroPoint) {
  // Input encoding spans [0.5, 3.05], so the low codes (x < 1) are out of domain. Output zero-point is 5.
  const float in_scale = 0.01f, out_scale = 0.01f;
  const int32_t in_offset = 50, out_offset = -5;
  const auto table = BuildAcoshLut8Bit(in_scale, in_offset, out_scale, out_offset, /*is_signed=*/false);
  ASSERT_EQ(table.size(), 256u);

  size_t out_of_domain = 0, in_domain = 0;
  for (int32_t code = 0; code < 256; ++code) {
    const float x = in_scale * static_cast<float>(code + in_offset);
    const int32_t expected = ExpectedAcoshEntry(in_scale, in_offset, code, out_scale, out_offset, 0, 255);
    EXPECT_EQ(table[code], expected) << "code " << code << " (x = " << x << ")";
    if (x < 1.0f) {
      ++out_of_domain;
      EXPECT_EQ(table[code], 5) << "out-of-domain code " << code << " must map to the output zero-point";
    } else {
      ++in_domain;
    }
  }
  EXPECT_GT(out_of_domain, 0u);
  EXPECT_GT(in_domain, 0u);
}

TEST(QnnUnit_Acosh_ComponentTest, Lut_U8_EndpointOneIsZero) {
  // Code 0 dequantizes to exactly x = 1.0 (scale 0.5, offset 2), the domain boundary: acosh(1) = 0 maps to the output
  // zero-point (0 here). The top code, x = 128.5, gives acosh = 5.549 -> about 222 at scale 0.025.
  const auto table = BuildAcoshLut8Bit(0.5f, /*in_offset=*/2, 0.025f, /*out_offset=*/0, /*is_signed=*/false);
  EXPECT_EQ(table[0], 0);
  EXPECT_NEAR(static_cast<int>(table[255]), 222, 1);
}

TEST(QnnUnit_Acosh_ComponentTest, Lut_S8_IndexedByBiasedCode) {
  // Signed codes -128..127 are stored at index code + 128. Input spans [0.6, 13.35]; output zero-point is -100.
  const float in_scale = 0.05f, out_scale = 0.03f;
  const int32_t in_offset = 140, out_offset = 100;
  const auto table = BuildAcoshLut8Bit(in_scale, in_offset, out_scale, out_offset, /*is_signed=*/true);
  ASSERT_EQ(table.size(), 256u);

  for (int32_t code = -128; code < 128; ++code) {
    const int32_t expected = ExpectedAcoshEntry(in_scale, in_offset, code, out_scale, out_offset, -128, 127);
    EXPECT_EQ(static_cast<int8_t>(table[code + 128]), expected) << "code " << code;
  }
  // x = 0.6 (code -128) is out of domain: output zero-point = -offset = -100.
  EXPECT_EQ(static_cast<int8_t>(table[0]), -100);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
