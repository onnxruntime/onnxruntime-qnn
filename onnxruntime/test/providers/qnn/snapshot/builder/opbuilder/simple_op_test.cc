// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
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

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
