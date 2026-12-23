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
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_graph_assertions.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_Flatten_OpBuilderTest : public ::testing::TestWithParam<FlattenSpec> {};

TEST_P(QnnSnapshot_Flatten_OpBuilderTest, Case) {
  const auto& s = GetParam();
  ASSERT_EQ(s.profile, FlattenProfile::Int32);
  constexpr auto dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  g_mock_init_reg.clear();

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "libQnnHtp.so not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  auto input = MakeMockIODef("input", dtype, s.input_shape);
  auto output = MakeMockIODef("output", dtype, s.output_shape);
  std::vector<FakeOpAttr> attrs;
  if (s.axis) attrs.push_back(FakeOpAttr::MakeInt64("axis", *s.axis));
  auto node = MakeMockNodeUnit("Flatten", {input}, {output}, "flatten", "", 13, 0, attrs);
  const auto* builder = qnn::GetOpBuilder("Flatten");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertFlattenGraph(wrapper->GetQnnJSONGraph(), s, "input", "output"));
  // Keep Flatten golden identities independent of the shared builder filename.
  ASSERT_FALSE(::testing::Test::HasFailure());
  AssertSnapshotJson(*wrapper, s.name, "snapshot/builder/opbuilder/flatten");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Flatten_OpBuilderTest, ::testing::ValuesIn(MakeFlattenOpBuilderSpecs()),
    [](const ::testing::TestParamInfo<FlattenSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
