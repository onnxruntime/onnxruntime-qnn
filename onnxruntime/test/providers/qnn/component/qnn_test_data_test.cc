// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime {
namespace test {

TEST(QnnUnit_TestData, RandomFloatInput_HasPortableFloatSequence) {
  const RandomFloatInputSpec sampling{-10.0f, 10.0f, 2345};
  const std::vector<float> expected{0x1.9b3fd8p+1f, -0x1.7fe0ep+2f, -0x1.ba5d64p+0f, 0x1.9172b8p+2f,
                                    0x1.ae57a8p+1f, -0x1.ef661cp+0f, -0x1.59ac26p+2f, 0x1.e0d458p+1f};
  EXPECT_EQ(MakeRandomFloatInput({2, 2, 2}, sampling), expected);
  EXPECT_EQ(MakeRandomFloatInput({2, 2}, sampling, 4), std::vector<float>(expected.begin() + 4, expected.end()));
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
