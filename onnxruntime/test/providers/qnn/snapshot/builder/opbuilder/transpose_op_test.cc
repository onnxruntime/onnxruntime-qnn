// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Graph-translation snapshots for the standalone Transpose OpBuilder.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/transpose/transpose_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {
namespace {

std::vector<FakeOpAttr> MakePermAttr(const std::vector<int64_t>& perm) {
  return {FakeOpAttr::MakeInt64s("perm", perm)};
}

void RunTransposeSnapshot(const TransposeSpec& spec, const std::string& golden_basename) {
  const auto& input_shape = spec.input_shape;
  const auto& output_shape = spec.output_shape;
  const auto& perm = spec.perm;
  const auto data_type = spec.profile == TransposeProfile::Int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                                 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const bool qdq = spec.profile == TransposeProfile::QdqU8;
  const char* expected_type = spec.expected_op;
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Transpose");
  ASSERT_NE(builder, nullptr);

  g_mock_init_reg.clear();
  const OrtValueInfo* scale = nullptr;
  const OrtValueInfo* zero_point = nullptr;
  if (qdq) {
    const auto qparams = GetTestInputQuantParams<uint8_t>(
        TestInputDef<float>(input_shape, false, spec.input_min, spec.input_max));
    scale = g_mock_init_reg.AddScalarFloat("scale", qparams.scale);
    zero_point = g_mock_init_reg.AddScalarUint8("zero_point", qparams.zero_point);
  }

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "libQnnHtp.so not available";

  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr) << "Failed to initialize QNN graph for snapshot test";

  auto input = qdq ? MakeMockQDQIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, input_shape, scale, zero_point)
                   : MakeMockIODef("input", data_type, input_shape);
  auto output = qdq ? MakeMockQDQIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, output_shape, scale, zero_point)
                    : MakeMockIODef("output", data_type, output_shape);
  auto node_unit = qdq ? MakeMockQDQNodeUnit("Transpose", {input}, {output}, "transpose", "", spec.opset, 0, MakePermAttr(perm))
                       : MakeMockNodeUnit("Transpose", {input}, {output}, "transpose", "", spec.opset, 0, MakePermAttr(perm));

  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(/*build_json_qnn_graph=*/true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto node = nodes.begin().value();
  AssertQnnGraphNode(node, expected_type, {"input"}, {"output"});
  const auto expected_dtype = qdq ? QNN_DATATYPE_UFIXED_POINT_8
                                  : (data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ? QNN_DATATYPE_INT_32
                                                                                      : QNN_DATATYPE_FLOAT_32);
  for (const auto& entry : std::vector<std::pair<std::string, std::vector<int64_t>>>{{"input", input_shape},
                                                                                     {"output", output_shape}}) {
    const auto& tensor = graph.at("tensors").at(entry.first);
    AssertQnnGraphTensor(tensor, entry.second, static_cast<uint32_t>(expected_dtype));
    if (qdq) {
      const auto expected = GetTestInputQuantParams<uint8_t>(
          TestInputDef<float>(input_shape, false, spec.input_min, spec.input_max));
      const auto& quant = wrapper->GetQnnTensorWrapper(entry.first).GetQnnQuantParams().Get();
      ASSERT_TRUE(quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET ||
                  quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET);
      const auto scale_offset = quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET
                                    ? Qnn_ScaleOffset_t{quant.bwScaleOffsetEncoding.scale, quant.bwScaleOffsetEncoding.offset}
                                    : quant.scaleOffsetEncoding;
      EXPECT_FLOAT_EQ(scale_offset.scale, expected.scale);
      EXPECT_EQ(scale_offset.offset, -static_cast<int32_t>(expected.zero_point));
    }
  }
  // Preserve existing golden identity when aligning the focused filename.
  AssertSnapshotJson(*wrapper, golden_basename, "snapshot/builder/opbuilder/transpose");
}

}  // namespace

TEST(QnnSnapshot_Transpose_OpBuilderTest, NormalPerm_Fp32) {
  RunTransposeSnapshot(kTransposeNormalFp32, "NormalPerm_Fp32");
}

TEST(QnnSnapshot_Transpose_OpBuilderTest, NormalPerm_Int32) {
  RunTransposeSnapshot(kTransposeNormalInt32, "NormalPerm_Int32");
}

TEST(QnnSnapshot_Transpose_OpBuilderTest, NormalPerm_QdqU8) {
  RunTransposeSnapshot(kTransposeNormalQdqU8, "NormalPerm_QdqU8");
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
