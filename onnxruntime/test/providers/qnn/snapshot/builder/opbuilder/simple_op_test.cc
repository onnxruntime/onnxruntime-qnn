// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <type_traits>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/depthtospace_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/spacetodepth_utils.h"

namespace onnxruntime::test {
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
