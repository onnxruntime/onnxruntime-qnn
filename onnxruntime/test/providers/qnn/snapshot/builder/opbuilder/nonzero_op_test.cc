// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<NonZeroSpec> MakeNonZeroSnapshotSpecs() {
  std::vector<NonZeroSpec> result;
  for (const auto& spec : GetNonZeroParitySpecs()) {
    if (spec.kind != NonZeroInputKind::QdqU8 && spec.kind != NonZeroInputKind::QdqU16) {
      result.push_back(spec);
    }
  }
  return result;
}

void RunNonZeroSnapshot(const NonZeroSpec& spec) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"X"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto dtype = spec.kind == NonZeroInputKind::Bool ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  auto input = MakeMockIODef("X", dtype, spec.input_shape);
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                              std::vector<int64_t>{static_cast<int64_t>(spec.input_shape.size()), ComputeNonZeroOutputCapacity(spec)});
  auto unit = MakeMockNodeUnit("NonZero", {input}, {output}, "nonzero_node", "", spec.opset);
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroScenarioGraph(wrapper->GetQnnJSONGraph(), spec));
  // NonZero -> Transpose -> output Cast; float additionally needs an input Cast.
  EXPECT_EQ(wrapper->GetQnnJSONGraph().at("graph").at("nodes").size(), spec.kind == NonZeroInputKind::Bool ? 3u : 4u);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/nonzero");
}

}  // namespace

class QnnSnapshot_NonZero_OpBuilderTest : public ::testing::TestWithParam<NonZeroSpec> {};
TEST_P(QnnSnapshot_NonZero_OpBuilderTest, Case) { RunNonZeroSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_NonZero_OpBuilderTest, ::testing::ValuesIn(MakeNonZeroSnapshotSpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_NonZero_OpBuilder_EnhancementTest : public ::testing::Test {};
TEST_F(QnnSnapshot_NonZero_OpBuilder_EnhancementTest, NonZero_NegativeAndSignedZero) {
  RunNonZeroSnapshot(GetNonZeroSignedZeroSpec());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
