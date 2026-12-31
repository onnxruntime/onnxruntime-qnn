// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD)

#include <cstdint>
#include <limits>
#include <vector>

#include "core/providers/qnn/builder/opbuilder/pad_op_utils.h"

namespace onnxruntime {
namespace test {
namespace {

struct PadAxesCase {
  size_t rank;
  std::vector<int64_t> pads;
  std::vector<int64_t> axes;
  std::vector<int64_t> expected;
};

class QnnUnit_PadAxesTest : public ::testing::TestWithParam<PadAxesCase> {};

TEST_P(QnnUnit_PadAxesTest, ExpandsSelectedAxes) {
  const auto& param = GetParam();
  std::vector<int64_t> expanded;
  ASSERT_TRUE(qnn::utils::ExpandPadAxes(param.rank, param.pads, param.axes, expanded));
  EXPECT_EQ(expanded, param.expected);
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_ValidAxes, QnnUnit_PadAxesTest,
    ::testing::Values(
        PadAxesCase{1, {1, 2}, {0}, {1, 2}},
        PadAxesCase{1, {-1, 2}, {-1}, {-1, 2}},
        PadAxesCase{2, {1, 2}, {-1}, {0, 1, 0, 2}},
        PadAxesCase{3, {1, 2, 3, 4}, {2, 0}, {2, 0, 1, 4, 0, 3}},
        PadAxesCase{4, {1, 2, 3, 4}, {-2, -1}, {0, 0, 1, 2, 0, 0, 3, 4}},
        PadAxesCase{4, {-1, 2, 0, -2}, {-1, 1}, {0, 2, 0, -1, 0, -2, 0, 0}},
        PadAxesCase{5, {1, 2, 3, 4}, {-5, -1}, {1, 0, 0, 0, 2, 3, 0, 0, 0, 4}},
        PadAxesCase{3, {1, 2, 3, 4, 5, 6}, {0, 1, 2}, {1, 2, 3, 4, 5, 6}},
        PadAxesCase{3, {}, {}, {0, 0, 0, 0, 0, 0}}));

class QnnUnit_InvalidPadAxesTest : public ::testing::TestWithParam<PadAxesCase> {};

TEST_P(QnnUnit_InvalidPadAxesTest, DeclinesWithoutChangingOutput) {
  const auto& param = GetParam();
  std::vector<int64_t> expanded{7, 8};
  EXPECT_FALSE(qnn::utils::ExpandPadAxes(param.rank, param.pads, param.axes, expanded));
  EXPECT_EQ(expanded, (std::vector<int64_t>{7, 8}));
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_InvalidAxes, QnnUnit_InvalidPadAxesTest,
    ::testing::Values(
        PadAxesCase{2, {1, 2}, {2}, {}},
        PadAxesCase{2, {1, 2}, {-3}, {}},
        PadAxesCase{2, {1, 2}, {std::numeric_limits<int64_t>::min()}, {}},
        PadAxesCase{2, {1, 2}, {std::numeric_limits<int64_t>::max()}, {}},
        PadAxesCase{3, {1, 2, 3, 4}, {1, 1}, {}},
        PadAxesCase{3, {1, 2, 3, 4}, {-1, 2}, {}},
        PadAxesCase{2, {1, 2, 3, 4, 5, 6}, {0, 1, -1}, {}},
        PadAxesCase{2, {1}, {0}, {}},
        PadAxesCase{2, {1, 2, 3}, {0}, {}},
        PadAxesCase{2, {1, 2}, {}, {}},
        PadAxesCase{2, {}, {0}, {}}));

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
