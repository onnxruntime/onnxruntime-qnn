// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime {
namespace test {

TEST(QnnUnit_TestData, RandomFloatInput_MatchesLegacyData) {
  for (const auto& shape : std::vector<std::vector<int64_t>>{{1, 3, 4, 4}, {1, 2, 3, 4, 4}}) {
    for (const auto& range : std::vector<std::pair<float, float>>{{-10.0f, 10.0f}, {-3.0f, 7.0f}}) {
      ModelTestBuilder model;
      MakeTestInput<float>(model, "input", TestInputDef<float>(shape, false, range.first, range.second));
      const auto& tensor = model.feeds_.at("input");
      const auto count = tensor.GetTensorTypeAndShapeInfo().GetElementCount();
      const auto* data = tensor.GetTensorData<float>();
      EXPECT_EQ(MakeRandomFloatInput(shape, {range.first, range.second, 2345}),
                std::vector<float>(data, data + count));
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
