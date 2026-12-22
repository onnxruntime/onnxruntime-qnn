// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "QnnOpDef.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/and_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/boolean_graph_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/depthtospace_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/not_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/or_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/spacetodepth_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/xor_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/relu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sigmoid_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/tanh_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/elu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/softplus_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardswish_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardsigmoid_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/gelu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/prelu_utils.h"

namespace onnxruntime::test {
namespace {

template <typename Spec>
void RunBooleanSnapshot(const Spec& spec, const std::string& op, const std::string& qnn_op) {
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder(op);
  ASSERT_NE(builder, nullptr);
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << QnnHtpBackendLibraryName() << " not available";

  std::vector<std::string> input_names;
  std::vector<OrtNodeUnitIODef> inputs;
  for (size_t i = 0; i < spec.input_shapes.size(); ++i) {
    input_names.push_back("input_defs_1_" + std::to_string(i));
    inputs.push_back(MakeMockIODef(input_names.back(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
                                   spec.input_shapes[i]));
  }
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, input_names, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.output_shape);
  auto node = MakeMockNodeUnit(op, inputs, {output}, op + "_node", "", spec.opset);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertBooleanGraph(wrapper->GetQnnJSONGraph().at("graph"), spec, qnn_op);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, op + "_" + spec.name);
}

}  // namespace

class QnnSnapshot_Not_OpBuilderTest : public ::testing::TestWithParam<NotSpec> {};
TEST_P(QnnSnapshot_Not_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "Not", QNN_OP_ELEMENT_WISE_NOT); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_Not_OpBuilderTest, ::testing::ValuesIn(kNotSpecs),
                         [](const ::testing::TestParamInfo<NotSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_And_OpBuilderTest : public ::testing::TestWithParam<AndSpec> {};
TEST_P(QnnSnapshot_And_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "And", QNN_OP_ELEMENT_WISE_AND); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_And_OpBuilderTest, ::testing::ValuesIn(kAndSpecs),
                         [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_Xor_OpBuilderTest : public ::testing::TestWithParam<XorSpec> {};
TEST_P(QnnSnapshot_Xor_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "Xor", QNN_OP_ELEMENT_WISE_XOR); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_Xor_OpBuilderTest, ::testing::ValuesIn(kXorSpecs),
                         [](const ::testing::TestParamInfo<XorSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_Or_OpBuilderTest : public ::testing::TestWithParam<OrSpec> {};
TEST_P(QnnSnapshot_Or_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "Or", QNN_OP_ELEMENT_WISE_OR); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_Or_OpBuilderTest, ::testing::ValuesIn(kOrSpecs),
                         [](const ::testing::TestParamInfo<OrSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_LeakyRelu_OpBuilderTest : public ::testing::TestWithParam<LeakyReluSpec> {};

TEST_P(QnnSnapshot_LeakyRelu_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeLeakyReluNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("LeakyRelu");
  ASSERT_NE(builder, nullptr);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));

  AssertLeakyReluGraph(wrapper->GetQnnJSONGraph(), spec);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/leakyrelu");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_LeakyRelu_OpBuilderTest, ::testing::ValuesIn(kLeakyReluSpecs),
    [](const ::testing::TestParamInfo<LeakyReluSpec>& info) { return std::string(info.param.name); });

namespace {

template <typename QType>
OrtNodeUnitIODef MakeShuffleQDQTensor(const std::string& name, const std::vector<int64_t>& shape,
                                      QuantParams<QType> qp) {
  const auto* scale = g_mock_init_reg.AddScalarFloat(name + "_scale", qp.scale);
  if constexpr (std::is_same_v<QType, uint16_t>) {
    return MakeMockQDQIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, shape, scale,
                            g_mock_init_reg.AddScalarUint16(name + "_zp", qp.zero_point));
  } else {
    return MakeMockQDQIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, shape, scale,
                            g_mock_init_reg.AddScalarUint8(name + "_zp", qp.zero_point));
  }
}

template <typename QType, typename GraphAssertion>
void RunShuffleQDQSnapshot(const QnnRealHtpBackendManagerContext& htp, const char* op, int schema_version,
                           const std::vector<FakeOpAttr>& attributes, const std::vector<int64_t>& input_nhwc,
                           const std::vector<int64_t>& output_nhwc, const TestInputDef<float>& input_definition,
                           const char* golden, GraphAssertion assert_graph) {
  g_mock_init_reg.clear();
  const auto input_qp = GetTestInputQuantParams<QType>(input_definition);
  // A shuffle only permutes values, so the float reference has the same extrema.
  const auto output_qp = GetDataQuantParams<QType>(gsl::span<const float>(input_definition.GetRawData()));
  auto input = MakeShuffleQDQTensor("input", input_nhwc, input_qp);
  auto output = MakeShuffleQDQTensor("output", output_nhwc, output_qp);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto node = MakeMockQDQNodeUnit(op, {input}, {output}, std::string(op) + "_node",
                                  kMSInternalNHWCDomain, schema_version, 0, attributes);
  const auto* builder = qnn::GetOpBuilder(op);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  ASSERT_NO_FATAL_FAILURE(assert_graph(wrapper->GetQnnJSONGraph(), dtype, input_qp, output_qp));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, golden, "snapshot/builder/opbuilder/simple_g07");
}

template <typename QType>
void RunDepthToSpaceQDQSnapshot(const QnnRealHtpBackendManagerContext& htp, const DepthToSpaceSpec& spec) {
  RunShuffleQDQSnapshot<QType>(htp, "DepthToSpace", spec.opset,
                               {FakeOpAttr::MakeInt64("blocksize", kDepthToSpaceBlock), FakeOpAttr::MakeString("mode", spec.mode)},
                               kDepthToSpaceInputNhwc, kDepthToSpaceOutputNhwc, MakeDepthToSpaceInput(), spec.golden_name,
                               [&](const nlohmann::json& graph, uint32_t dtype, auto input_qp, auto output_qp) {
                                 AssertDepthToSpaceGraph(graph, spec, dtype, true, input_qp.scale, -static_cast<int32_t>(input_qp.zero_point),
                                                         output_qp.scale, -static_cast<int32_t>(output_qp.zero_point));
                               });
}

template <typename QType>
void RunSpaceToDepthQDQSnapshot(const QnnRealHtpBackendManagerContext& htp, const SpaceToDepthSpec& spec) {
  // SpaceToDepth schema version 1 is in effect at the legacy model's opset 11.
  RunShuffleQDQSnapshot<QType>(htp, "SpaceToDepth", 1, {FakeOpAttr::MakeInt64("blocksize", spec.block_size)},
                               spec.input_nhwc, spec.output_nhwc, MakeSpaceToDepthInput(spec), spec.golden_name,
                               [&](const nlohmann::json& graph, uint32_t dtype, auto input_qp, auto output_qp) {
                                 AssertSpaceToDepthGraph(graph, spec, dtype, true, input_qp.scale, -static_cast<int32_t>(input_qp.zero_point),
                                                         output_qp.scale, -static_cast<int32_t>(output_qp.zero_point));
                               });
}

class ShuffleOpBuilderSnapshot : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!htp_.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  }

  QnnRealHtpBackendManagerContext htp_;
};

using QnnSnapshot_DepthToSpace_OpBuilderTest = ShuffleOpBuilderSnapshot;
using QnnSnapshot_SpaceToDepth_OpBuilderTest = ShuffleOpBuilderSnapshot;

}  // namespace

TEST_F(QnnSnapshot_DepthToSpace_OpBuilderTest, QDQU8Crd) {
  RunDepthToSpaceQDQSnapshot<uint8_t>(htp_, kDepthToSpaceQDQU8Crd);
}

TEST_F(QnnSnapshot_DepthToSpace_OpBuilderTest, QDQU16Crd) {
  RunDepthToSpaceQDQSnapshot<uint16_t>(htp_, kDepthToSpaceQDQU16Crd);
}

TEST_F(QnnSnapshot_DepthToSpace_OpBuilderTest, QDQU8Dcr) {
  RunDepthToSpaceQDQSnapshot<uint8_t>(htp_, kDepthToSpaceQDQU8Dcr);
}

TEST_F(QnnSnapshot_SpaceToDepth_OpBuilderTest, QDQU8Block2) {
  RunSpaceToDepthQDQSnapshot<uint8_t>(htp_, kSpaceToDepthQDQU8Block2);
}

TEST_F(QnnSnapshot_SpaceToDepth_OpBuilderTest, QDQU16Block2) {
  RunSpaceToDepthQDQSnapshot<uint16_t>(htp_, kSpaceToDepthQDQU16Block2);
}

}  // namespace onnxruntime::test

namespace onnxruntime::test {
namespace {
template <typename QType>
inline MockNodeUnit MakeReluQDQNodeUnit(const ReluSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeReluInput(spec));
  const auto output = MakeReluOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Relu", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Relu_node", spec.domain, spec.opset, 0, std::move(attrs));
}
template <typename QType>
inline MockNodeUnit MakeSigmoidQDQNodeUnit(const SigmoidSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeSigmoidInput(spec));
  const bool mixed = std::string(spec.name) == "Sigmoid_U16In_U8Out_Mixed";
  const auto mixed_input = GetTestInputQuantParams<uint16_t>(MakeSigmoidInput(spec));
  const auto output = MakeSigmoidOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", mixed ? mixed_input.scale : input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = mixed ? g_mock_init_reg.AddScalarUint16("input_zp", mixed_input.zero_point) : g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Sigmoid", {MakeMockQDQIODef("data", mixed ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Sigmoid_node", spec.domain, spec.opset, 0, std::move(attrs));
}
template <typename QType>
inline MockNodeUnit MakeTanhQDQNodeUnit(const TanhSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeTanhInput(spec));
  const auto output = MakeTanhOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Tanh", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Tanh_node", spec.domain, spec.opset, 0, std::move(attrs));
}
template <typename QType>
inline MockNodeUnit MakeEluQDQNodeUnit(const EluSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeEluInput(spec));
  const auto output = MakeEluOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Elu", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Elu_node", spec.domain, spec.opset, 0, std::move(attrs));
}
template <typename QType>
inline MockNodeUnit MakeSoftplusQDQNodeUnit(const SoftplusSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeSoftplusInput(spec));
  const auto output = MakeSoftplusOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Softplus", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Softplus_node", spec.domain, spec.opset, 0, std::move(attrs));
}
template <typename QType>
inline MockNodeUnit MakeHardSwishQDQNodeUnit(const HardSwishSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeHardSwishInput(spec));
  const auto output = MakeHardSwishOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("HardSwish", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "HardSwish_node", spec.domain, spec.opset, 0, std::move(attrs));
}
inline MockNodeUnit MakeHardSwishTypedNodeUnit(const HardSwishSpec& spec) {
  g_mock_init_reg.clear();
  const auto dtype = std::string(spec.mode) == "Fp16" ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<FakeOpAttr> attrs;
  return MakeMockNodeUnit("HardSwish", {MakeMockIODef("data", dtype, spec.shape)}, {MakeMockIODef("output", dtype, spec.shape)},
                          "HardSwish_node", spec.domain, spec.opset, 0, std::move(attrs));
}

template <typename QType>
inline MockNodeUnit MakeHardSigmoidQDQNodeUnit(const HardSigmoidSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeHardSigmoidInput(spec));
  const auto output = MakeHardSigmoidOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  if (spec.custom_attributes) {
    attrs = {FakeOpAttr::MakeFloat("alpha", 0.1f), FakeOpAttr::MakeFloat("beta", 0.4f)};
  }
  return MakeMockQDQNodeUnit("HardSigmoid", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "HardSigmoid_node", spec.domain, spec.opset, 0, std::move(attrs));
}
inline MockNodeUnit MakeHardSigmoidTypedNodeUnit(const HardSigmoidSpec& spec) {
  g_mock_init_reg.clear();
  const auto dtype = std::string(spec.mode) == "Fp16" ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<FakeOpAttr> attrs;
  if (spec.custom_attributes) {
    attrs = {FakeOpAttr::MakeFloat("alpha", 0.1f), FakeOpAttr::MakeFloat("beta", 0.4f)};
  }
  return MakeMockNodeUnit("HardSigmoid", {MakeMockIODef("data", dtype, spec.shape)}, {MakeMockIODef("output", dtype, spec.shape)},
                          "HardSigmoid_node", spec.domain, spec.opset, 0, std::move(attrs));
}

template <typename QType>
inline MockNodeUnit MakeGeluQDQNodeUnit(const GeluSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakeGeluInput(spec));
  const auto output = MakeGeluOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  return MakeMockQDQNodeUnit("Gelu", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "Gelu_node", spec.domain, spec.opset, 0, std::move(attrs));
}
template <typename QType>
inline MockNodeUnit MakePReluQDQNodeUnit(const PReluSpec& spec) {
  g_mock_init_reg.clear();
  const auto input = GetTestInputQuantParams<QType>(MakePReluInput(spec));
  const auto output = MakePReluOutputQuantParams<QType>(spec);
  const auto* input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input.scale);
  const auto* output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output.scale);
  const OrtValueInfo* input_zp;
  const OrtValueInfo* output_zp;
  if constexpr (std::is_same_v<QType, uint16_t>) {
    input_zp = g_mock_init_reg.AddScalarUint16("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint16("output_zp", output.zero_point);
  } else {
    input_zp = g_mock_init_reg.AddScalarUint8("input_zp", input.zero_point);
    output_zp = g_mock_init_reg.AddScalarUint8("output_zp", output.zero_point);
  }
  const auto dtype = std::is_same_v<QType, uint16_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  std::vector<FakeOpAttr> attrs;
  const auto slope_params = GetTestInputQuantParams<uint8_t>(MakePReluInputs(spec)[1]);
  const auto* slope_scale = g_mock_init_reg.AddScalarFloat("slope_scale", slope_params.scale);
  const auto* slope_zp = g_mock_init_reg.AddScalarUint8("slope_zp", slope_params.zero_point);
  if (std::string(spec.name) == "BinaryOp_PRelu_StaticSlopes") {
    const auto values = GetFloatDataInRange(-1.0f, 1.0f, 8);
    std::vector<uint8_t> quantized(values.size());
    QuantizeValues<float, uint8_t>(values, quantized, spec.shape, gsl::span<const float>(&slope_params.scale, 1), gsl::span<const uint8_t>(&slope_params.zero_point, 1), std::nullopt);
    g_mock_init_reg.AddTensorUint8("slope", spec.shape, quantized);
  }
  return MakeMockQDQNodeUnit("PRelu", {MakeMockQDQIODef("data", dtype, spec.shape, input_scale, input_zp), MakeMockQDQIODef("slope", dtype, spec.shape, slope_scale, slope_zp)},
                             {MakeMockQDQIODef("output", dtype, spec.shape, output_scale, output_zp)},
                             "PRelu_node", spec.domain, spec.opset, 0, std::move(attrs));
}

void RunReluQDQU8Snapshot(const ReluSpec& spec) {
  auto options = MakeReluProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeReluQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Relu");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertReluGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunSigmoidQDQU16Snapshot(const SigmoidSpec& spec) {
  auto options = MakeSigmoidProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = std::string(spec.name) == "Sigmoid_U16In_U8Out_Mixed" ? MakeSigmoidQDQNodeUnit<uint8_t>(spec) : MakeSigmoidQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Sigmoid");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSigmoidGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunSigmoidQDQU8Snapshot(const SigmoidSpec& spec) {
  auto options = MakeSigmoidProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeSigmoidQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Sigmoid");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSigmoidGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunTanhQDQU16Snapshot(const TanhSpec& spec) {
  auto options = MakeTanhProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeTanhQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Tanh");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertTanhGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunTanhQDQU8Snapshot(const TanhSpec& spec) {
  auto options = MakeTanhProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeTanhQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Tanh");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertTanhGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunEluQDQU16Snapshot(const EluSpec& spec) {
  auto options = MakeEluProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeEluQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Elu");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertEluGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunEluQDQU8Snapshot(const EluSpec& spec) {
  auto options = MakeEluProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeEluQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Elu");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertEluGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunSoftplusQDQU16Snapshot(const SoftplusSpec& spec) {
  auto options = MakeSoftplusProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeSoftplusQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Softplus");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSoftplusGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunSoftplusQDQU8Snapshot(const SoftplusSpec& spec) {
  auto options = MakeSoftplusProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeSoftplusQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Softplus");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertSoftplusGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunHardSwishFp32Snapshot(const HardSwishSpec& spec) {
  auto options = MakeHardSwishProviderOptions(spec);
  QNN_SKIP_TEST_ON_ARM64("Fails on ARM64/AARCH64");
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeHardSwishTypedNodeUnit(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("HardSwish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertHardSwishGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunHardSwishQDQU16Snapshot(const HardSwishSpec& spec) {
  auto options = MakeHardSwishProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeHardSwishQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("HardSwish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertHardSwishGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunHardSwishQDQU8Snapshot(const HardSwishSpec& spec) {
  auto options = MakeHardSwishProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeHardSwishQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("HardSwish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertHardSwishGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunHardSigmoidFp16Snapshot(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeHardSigmoidTypedNodeUnit(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("HardSigmoid");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertHardSigmoidGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunHardSigmoidQDQU16Snapshot(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeHardSigmoidQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("HardSigmoid");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertHardSigmoidGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunHardSigmoidQDQU8Snapshot(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeHardSigmoidQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("HardSigmoid");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertHardSigmoidGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunGeluQDQU16Snapshot(const GeluSpec& spec) {
  auto options = MakeGeluProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeGeluQDQNodeUnit<uint16_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Gelu");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertGeluGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void RunGeluQDQU8Snapshot(const GeluSpec& spec) {
  auto options = MakeGeluProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeGeluQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("Gelu");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertGeluGraph(wrapper->GetQnnJSONGraph(), spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
void AssertPReluStaticSlopePayload(const qnn::QnnModelWrapper& wrapper, const PReluSpec& spec) {
  if (std::string(spec.name) != "BinaryOp_PRelu_StaticSlopes") return;
  const auto values = GetFloatDataInRange(-1.0f, 1.0f, 8);
  const auto params = GetTestInputQuantParams<uint8_t>(MakePReluInputs(spec)[1]);
  std::vector<uint8_t> expected(values.size());
  QuantizeValues<float, uint8_t>(values, expected, spec.shape, gsl::span<const float>(&params.scale, 1), gsl::span<const uint8_t>(&params.zero_point, 1), std::nullopt);
  const auto& tensor = wrapper.GetQnnTensorWrapper("slope");
  ASSERT_EQ(tensor.GetTensorType(), QNN_TENSOR_TYPE_STATIC);
  const auto buffer = qnn::GetQnnTensorClientBuf(tensor.GetQnnTensor());
  ASSERT_EQ(buffer.dataSize, expected.size());
  ASSERT_NE(buffer.data, nullptr);
  EXPECT_EQ(std::vector<uint8_t>(static_cast<const uint8_t*>(buffer.data), static_cast<const uint8_t*>(buffer.data) + buffer.dataSize), expected);
}
void RunPReluQDQU8Snapshot(const PReluSpec& spec) {
  auto options = MakePReluProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  OpBuilderTestContext context;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakePReluQDQNodeUnit<uint8_t>(spec);
  SetupMockInitRegistryStubs(context);
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, (std::string(spec.name) == "BinaryOp_PRelu_StaticSlopes" ? std::vector<std::string>{"data"} : std::vector<std::string>{"data", "slope"}), {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("PRelu");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertPReluGraph(wrapper->GetQnnJSONGraph(), spec));
  ASSERT_NO_FATAL_FAILURE(AssertPReluStaticSlopePayload(*wrapper, spec));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}
}  // namespace
class QnnSnapshot_SimpleOp_OpBuilder_G04Test : public QnnHTPBackendTests {};
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSwish_FP32) {
  RunHardSwishFp32Snapshot(GetHardSwishSpec("UnaryOp_HardSwish_FP32"));
}
#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Relu) {
  RunReluQDQU8Snapshot(GetReluSpec("UnaryOp_Relu"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, DedicatedOpType_Relu) {
  RunReluQDQU8Snapshot(GetReluSpec("DedicatedOpType_Relu"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Sigmoid) {
  RunSigmoidQDQU8Snapshot(GetSigmoidSpec("UnaryOp_Sigmoid"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Sigmoid_U16) {
  RunSigmoidQDQU16Snapshot(GetSigmoidSpec("UnaryOp_Sigmoid_U16"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, DedicatedOpType_Sigmoid) {
  RunSigmoidQDQU8Snapshot(GetSigmoidSpec("DedicatedOpType_Sigmoid"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, Sigmoid_U16In_U8Out_Mixed) {
  RunSigmoidQDQU16Snapshot(GetSigmoidSpec("Sigmoid_U16In_U8Out_Mixed"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Tanh) {
  RunTanhQDQU8Snapshot(GetTanhSpec("UnaryOp_Tanh"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Tanh_U16) {
  RunTanhQDQU16Snapshot(GetTanhSpec("UnaryOp_Tanh_U16"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, DedicatedOpType_Tanh) {
  RunTanhQDQU8Snapshot(GetTanhSpec("DedicatedOpType_Tanh"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Elu) {
  RunEluQDQU8Snapshot(GetEluSpec("UnaryOp_Elu"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Elu_U16) {
  RunEluQDQU16Snapshot(GetEluSpec("UnaryOp_Elu_U16"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, DedicatedOpType_Elu) {
  RunEluQDQU8Snapshot(GetEluSpec("DedicatedOpType_Elu"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Softplus_U8) {
  RunSoftplusQDQU8Snapshot(GetSoftplusSpec("UnaryOp_Softplus_U8"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Softplus_U16) {
  RunSoftplusQDQU16Snapshot(GetSoftplusSpec("UnaryOp_Softplus_U16"));
}

TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSwish) {
  RunHardSwishQDQU8Snapshot(GetHardSwishSpec("UnaryOp_HardSwish"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSwish_U16) {
  RunHardSwishQDQU16Snapshot(GetHardSwishSpec("UnaryOp_HardSwish_U16"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSigmoid_QU8) {
  RunHardSigmoidQDQU8Snapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_QU8"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSigmoid_QU16) {
  RunHardSigmoidQDQU16Snapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_QU16"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSigmoid_QDQ_Supported) {
  RunHardSigmoidQDQU8Snapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_QDQ_Supported"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSigmoid_FP16_Rank3Defaults) {
  RunHardSigmoidFp16Snapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP16_Rank3Defaults"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_HardSigmoid_FP16_Rank4CustomAttrs) {
  RunHardSigmoidFp16Snapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP16_Rank4CustomAttrs"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Gelu) {
  RunGeluQDQU8Snapshot(GetGeluSpec("UnaryOp_Gelu"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, UnaryOp_Gelu_U16) {
  RunGeluQDQU16Snapshot(GetGeluSpec("UnaryOp_Gelu_U16"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, BinaryOp_PRelu_DynamicSlopes) {
  RunPReluQDQU8Snapshot(GetPReluSpec("BinaryOp_PRelu_DynamicSlopes"));
}
TEST_F(QnnSnapshot_SimpleOp_OpBuilder_G04Test, BinaryOp_PRelu_StaticSlopes) {
  RunPReluQDQU8Snapshot(GetPReluSpec("BinaryOp_PRelu_StaticSlopes"));
}

#endif  // legacy HTP platforms
}  // namespace onnxruntime::test
#endif
