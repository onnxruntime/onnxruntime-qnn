// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_specs.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_graph_assertions.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_Flatten_OpBuilderTest : public ::testing::TestWithParam<FlattenSpec> {};

TEST_P(QnnSnapshot_Flatten_OpBuilderTest, Case) {
  const auto& s = GetParam();
  const bool u16 = s.profile == FlattenProfile::QdqU16;
  const bool qdq = u16 || s.profile == FlattenProfile::QdqU8 || s.profile == FlattenProfile::QdqU8GraphIO;
  const auto dtype = qdq ? (u16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8)
                         : (s.profile == FlattenProfile::Int32 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                               : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

  const bool graph_io = s.profile == FlattenProfile::QdqU8GraphIO;
  QnnTestQparams input_qparams{1.0f, 0};
  QnnTestQparams output_qparams{1.0f, 0};
  if (qdq && !graph_io) {
    const auto quant_type = u16 ? QnnTestQuantType::UInt16 : QnnTestQuantType::UInt8;
    const auto values = MakeRandomFloatInput(s.input_shape, s.input_data);
    input_qparams = ComputeTestQparams(s.input_data.min, s.input_data.max, quant_type);
    // Flatten preserves values, so its output range is the actual input range.
    output_qparams = ComputeTestQparams(values, quant_type);
  }
  g_mock_init_reg.clear();
  const OrtValueInfo* input_scale = nullptr;
  const OrtValueInfo* input_zero_point = nullptr;
  const OrtValueInfo* output_scale = nullptr;
  const OrtValueInfo* output_zero_point = nullptr;
  if (qdq) {
    input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_qparams.scale);
    output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_qparams.scale);
    input_zero_point = u16 ? g_mock_init_reg.AddScalarUint16("input_zero_point", static_cast<uint16_t>(input_qparams.zero_point))
                           : g_mock_init_reg.AddScalarUint8("input_zero_point", static_cast<uint8_t>(input_qparams.zero_point));
    output_zero_point = u16 ? g_mock_init_reg.AddScalarUint16("output_zero_point", static_cast<uint16_t>(output_qparams.zero_point))
                            : g_mock_init_reg.AddScalarUint8("output_zero_point", static_cast<uint8_t>(output_qparams.zero_point));
  }

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "libQnnHtp.so not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto input = qdq ? MakeMockQDQIODef("input", dtype, s.input_shape, input_scale, input_zero_point)
                   : MakeMockIODef("input", dtype, s.input_shape);
  auto output = qdq ? MakeMockQDQIODef("output", dtype, s.output_shape, output_scale, output_zero_point)
                    : MakeMockIODef("output", dtype, s.output_shape);
  std::vector<FakeOpAttr> attrs;
  if (s.axis) attrs.push_back(FakeOpAttr::MakeInt64("axis", *s.axis));
  auto node = qdq ? MakeMockQDQNodeUnit("Flatten", {input}, {output}, "flatten", "", 13, 0, attrs)
                  : MakeMockNodeUnit("Flatten", {input}, {output}, "flatten", "", 13, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("Flatten");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto qnn_dtype = qdq ? (u16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8)
                             : (s.profile == FlattenProfile::Int32 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32);
  ASSERT_NO_FATAL_FAILURE(AssertFlattenReshapeGraph(wrapper->GetQnnJSONGraph(), "input", "output",
                                                    s.input_shape, s.output_shape, qnn_dtype, !qdq || graph_io));
  if (qdq) {
    for (const auto& entry : std::vector<std::pair<std::string, QnnTestQparams>>{{"input", input_qparams}, {"output", output_qparams}}) {
      const auto& quant = wrapper->GetQnnTensorWrapper(entry.first).GetQnnQuantParams().Get();
      const auto scale_offset = quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET
                                    ? Qnn_ScaleOffset_t{quant.bwScaleOffsetEncoding.scale, quant.bwScaleOffsetEncoding.offset}
                                    : quant.scaleOffsetEncoding;
      EXPECT_FLOAT_EQ(scale_offset.scale, entry.second.scale);
      EXPECT_EQ(scale_offset.offset, -static_cast<int32_t>(entry.second.zero_point));
    }
  }
  // Keep Flatten golden identities independent of the shared builder filename.
  AssertSnapshotJson(*wrapper, s.name, "snapshot/builder/opbuilder/flatten");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Flatten_OpBuilderTest, ::testing::ValuesIn(GetFlattenHtpSpecs()),
    [](const ::testing::TestParamInfo<FlattenSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
