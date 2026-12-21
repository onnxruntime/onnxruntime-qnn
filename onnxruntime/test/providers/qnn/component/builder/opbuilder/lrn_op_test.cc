// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lrn/lrn_specs.h"

namespace onnxruntime {
namespace test {
namespace {

void AssertLRNSupport(const LrnSpec& spec, bool supported) {
  g_mock_init_reg.clear();
  qnn::utils::UniqueNameGenerator().Reset();
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::CPU);
  auto node = MakeMockNodeUnit("LRN", {MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape)},
                               {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape)},
                               "lrn", "", 13, 0, {FakeOpAttr::MakeInt64("size", spec.size)});
  const auto* builder = qnn::GetOpBuilder("LRN");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  if (supported) {
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  } else {
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find("size attribute must be odd"), std::string::npos);
  }
  // This first NCHW capability pass validates support, before graph emission.
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
}

}  // namespace

class QnnUnit_LRN_OpBuilderTest : public ::testing::Test,
                                  public ::testing::WithParamInterface<LrnSpec> {};

TEST_P(QnnUnit_LRN_OpBuilderTest, Case) {
  ASSERT_NO_FATAL_FAILURE(AssertLRNSupport(GetParam(), true));
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_LRN_OpBuilderTest, ::testing::ValuesIn(kLrnParitySpecs),
    [](const ::testing::TestParamInfo<LrnSpec>& info) { return std::string(info.param.name); });

TEST_F(QnnUnit_LRN_OpBuilderTest, RejectEvenSize) {
  ASSERT_NO_FATAL_FAILURE(AssertLRNSupport({"RejectEvenSize", 4}, false));
}

}  // namespace test
}  // namespace onnxruntime

#endif
