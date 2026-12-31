// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

MockNodeUnit MakeGroupNormalizationNode(int64_t groups,
                                        bool channel_last,
                                        const std::vector<int64_t>& scale_shape = {4},
                                        const std::vector<int64_t>& bias_shape = {4}) {
  const std::vector<int64_t> shape = channel_last ? std::vector<int64_t>{1, 2, 4} : std::vector<int64_t>{1, 4, 2};
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape);
  auto scale = MakeMockIODef("scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, scale_shape);
  auto bias = MakeMockIODef("bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, bias_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape);
  return MakeMockNodeUnit("GroupNormalization", {input, scale, bias}, {output}, "groupnorm",
                          channel_last ? kMSInternalNHWCDomain : "", 21, 0,
                          {FakeOpAttr::MakeInt64("num_groups", groups)});
}

std::string GetGroupNormalizationGroupCountError(int64_t groups, bool translate, bool channel_last = false) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::CPU);
  auto node = MakeGroupNormalizationNode(groups, translate || channel_last);
  const auto* builder = qnn::GetOpBuilder("GroupNormalization");
  auto status = translate ? builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false)
                          : builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  return status.IsOK() ? std::string{} : status.GetErrorMessage();
}

}  // namespace

TEST(QnnUnit_GroupNormalization_ComponentTest, IsOpSupported_RejectsInvalidGroupCountsBeforeModulo) {
  ASSERT_NE(qnn::GetOpBuilder("GroupNormalization"), nullptr);
  for (bool channel_last : {false, true}) {
    SCOPED_TRACE(channel_last);
    for (int64_t groups : {int64_t{-1}, int64_t{0}, int64_t{5}, int64_t{1} << 32,
                           (int64_t{1} << 32) + 2, std::numeric_limits<int64_t>::max()}) {
      SCOPED_TRACE(groups);
      auto error = GetGroupNormalizationGroupCountError(groups, false, channel_last);
      ASSERT_FALSE(error.empty());
      EXPECT_NE(error.find("range [1, num_channels]"), std::string::npos);
    }
  }
}

TEST(QnnUnit_GroupNormalization_ComponentTest, AddToModelBuilder_RejectsInvalidGroupCountsBeforeNarrowing) {
  ASSERT_NE(qnn::GetOpBuilder("GroupNormalization"), nullptr);
  for (int64_t groups : {int64_t{-1}, int64_t{0}, int64_t{1} << 32,
                         (int64_t{1} << 32) + 2, std::numeric_limits<int64_t>::max()}) {
    SCOPED_TRACE(groups);
    auto error = GetGroupNormalizationGroupCountError(groups, true);
    ASSERT_FALSE(error.empty());
    EXPECT_NE(error.find("outside the supported uint32 range"), std::string::npos);
  }
}

TEST(QnnUnit_GroupNormalization_ComponentTest, IsOpSupported_RejectsNonDivisor) {
  auto error = GetGroupNormalizationGroupCountError(3, false);
  ASSERT_FALSE(error.empty());
  EXPECT_NE(error.find("divisible by num_groups"), std::string::npos);
}

TEST(QnnUnit_GroupNormalization_ComponentTest, ValidGroupCounts_SupportAndTranslationSucceed) {
  for (int64_t groups : {1, 2, 4}) {
    SCOPED_TRACE(groups);
    EXPECT_TRUE(GetGroupNormalizationGroupCountError(groups, false).empty());
    EXPECT_TRUE(GetGroupNormalizationGroupCountError(groups, true).empty());
  }
}

TEST(QnnUnit_GroupNormalization_ComponentTest, IsOpSupported_RejectsWrongPerChannelAffineShape) {
  const auto* builder = qnn::GetOpBuilder("GroupNormalization");
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  for (bool channel_last : {false, true}) {
    SCOPED_TRACE(channel_last);
    {
      auto node = MakeGroupNormalizationNode(2, channel_last, {2}, {4});
      auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
      ASSERT_FALSE(status.IsOK());
      EXPECT_NE(status.GetErrorMessage().find("input 1 (scale) must have 1D shape [channel]"), std::string::npos);
    }
    {
      auto node = MakeGroupNormalizationNode(2, channel_last, {4}, {2});
      auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
      ASSERT_FALSE(status.IsOK());
      EXPECT_NE(status.GetErrorMessage().find("input 2 (bias) must have 1D shape [channel]"), std::string::npos);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
