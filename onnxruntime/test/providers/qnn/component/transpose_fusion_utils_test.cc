// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <optional>
#include <vector>

#include "core/providers/qnn/builder/qnn_node_group/transpose_reshape_transpose_fusion_utils.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

using qnn::utils::GetTransposePerm;

// Call the fusion's permutation helper directly so invalid attributes are not
// intercepted by ONNX model loading or an execution provider's kernel validation.
TEST(QnnUnit_TransposeFusionUtilsTest, MissingPermReversesRankThree) {
  const auto perm = GetTransposePerm(std::nullopt, 3, 3);
  ASSERT_TRUE(perm.has_value());
  EXPECT_EQ(*perm, (std::vector<int64_t>{2, 1, 0}));
}

TEST(QnnUnit_TransposeFusionUtilsTest, MissingPermReversesRankTwo) {
  const auto perm = GetTransposePerm(std::nullopt, 2, 2);
  ASSERT_TRUE(perm.has_value());
  EXPECT_EQ(*perm, (std::vector<int64_t>{1, 0}));
}

TEST(QnnUnit_TransposeFusionUtilsTest, ExplicitPermIsPreserved) {
  const std::vector<int64_t> expected{1, 2, 0};
  const auto perm = GetTransposePerm(expected, 3, 3);
  ASSERT_TRUE(perm.has_value());
  EXPECT_EQ(*perm, expected);
}

TEST(QnnUnit_TransposeFusionUtilsTest, ExplicitEmptyPermIsRejectedForTensor) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{}, 3, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, ShortPermIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{1, 0}, 3, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, LongPermIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{2, 1, 0, 0}, 3, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, MissingPermWithRankMismatchIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::nullopt, 3, 2).has_value());
  EXPECT_FALSE(GetTransposePerm(std::nullopt, 2, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, ExplicitPermWithRankMismatchIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{2, 1, 0}, 3, 2).has_value());
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{1, 0}, 2, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, DuplicateAxisIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{0, 0, 2}, 3, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, NegativeAxisIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{-1, 1, 0}, 3, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, OutOfRangeAxisIsRejected) {
  EXPECT_FALSE(GetTransposePerm(std::vector<int64_t>{3, 1, 0}, 3, 3).has_value());
}

TEST(QnnUnit_TransposeFusionUtilsTest, ScalarPermCanBeMissingOrEmpty) {
  const auto missing_perm = GetTransposePerm(std::nullopt, 0, 0);
  ASSERT_TRUE(missing_perm.has_value());
  EXPECT_TRUE(missing_perm->empty());

  const auto explicit_perm = GetTransposePerm(std::vector<int64_t>{}, 0, 0);
  ASSERT_TRUE(explicit_perm.has_value());
  EXPECT_TRUE(explicit_perm->empty());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
