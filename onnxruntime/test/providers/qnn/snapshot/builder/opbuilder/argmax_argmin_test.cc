// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/argmax_argmin/argmax_argmin_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void RunArgMaxArgMinSnapshot(const ArgMaxMinSpec& spec, const char* case_name) {
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);

  g_mock_init_reg.clear();
  const TestInputDef<float> input_def(spec.input_shape, false, kArgMaxMinInputMin, kArgMaxMinInputMax);
  const auto qparams = GetTestInputQuantParams<uint8_t>(input_def);
  const auto* scale = g_mock_init_reg.AddScalarFloat("input_scale", qparams.scale);
  const auto* zero_point = g_mock_init_reg.AddScalarUint8("input_zero_point", qparams.zero_point);

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "libQnnHtp.so not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"X"}, {"Y"});
  ASSERT_NE(wrapper, nullptr) << "Failed to initialize QNN graph for ArgMax/ArgMin snapshot";

  auto input = MakeMockQDQIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.input_shape, scale, zero_point);
  // ArgMax/ArgMin return unquantized indices. Graph outputs require the INT32-to-INT64 conversion.
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, spec.output_shape);
  std::vector<FakeOpAttr> attrs;
  if (spec.axis) attrs.push_back(FakeOpAttr::MakeInt64("axis", *spec.axis));
  if (spec.keepdims) attrs.push_back(FakeOpAttr::MakeInt64("keepdims", *spec.keepdims));
  auto node_unit = MakeMockQDQNodeUnit(spec.op_type, {input}, {output}, "argm", "", kArgMaxMinOpset, 0,
                                       std::move(attrs));
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(/*build_json_qnn_graph=*/true));
  ASSERT_NO_FATAL_FAILURE(AssertArgMaxArgMinGraph(wrapper->GetQnnJSONGraph(), spec, QNN_DATATYPE_UFIXED_POINT_8));
  ASSERT_FALSE(::testing::Test::HasFailure());
  AssertSnapshotJson(*wrapper, std::string(spec.op_type) + "_" + case_name);
}

void RunArgMaxArgMinSnapshots(const std::vector<ArgMaxMinSpec>& specs, const char* case_name) {
  for (const auto& spec : specs) {
    SCOPED_TRACE(spec.op_type);
    RunArgMaxArgMinSnapshot(spec, case_name);
    // Golden updates report skip; continue so both operator goldens are written.
    if (::testing::Test::HasFatalFailure()) return;
  }
}

}  // namespace

// Keep these testcase identities identical to their paired Accuracy cases.
TEST(QnnSnapshot_ArgMaxMin_OpBuilderTest, DefaultAttrs_QdqU8) {
  RunArgMaxArgMinSnapshots(kArgMaxMinDefaultAttrsSpecs, "DefaultAttrs_QdqU8");
}

TEST(QnnSnapshot_ArgMaxMin_OpBuilderTest, AxisLast_QdqU8) {
  RunArgMaxArgMinSnapshots(kArgMaxMinAxisLastSpecs, "AxisLast_QdqU8");
}

TEST(QnnSnapshot_ArgMaxMin_OpBuilderTest, KeepDimsFalse_QdqU8) {
  RunArgMaxArgMinSnapshots(kArgMaxMinKeepDimsFalseSpecs, "KeepDimsFalse_QdqU8");
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
