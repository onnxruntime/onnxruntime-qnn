// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <cstdint>
#include <functional>
#include <vector>

#include "test/providers/qnn/test_support/builder/opbuilder/gather/gather_utils.h"

namespace onnxruntime {
namespace test {

// The variable-width oracle is implemented by the NonZero Accuracy owner.
// Both owners are compiled into the same target under the same Accuracy gate.
void RunNonZeroAccuracy(const NonZeroSpec& spec, const GetTestModelFn& build_model,
                        const std::function<void(const nlohmann::json&)>& check_graph,
                        std::vector<Ort::Value>& expected, std::vector<Ort::Value>& actual,
                        size_t output_count, bool skip_fp16_on_linux_arm64);

class QnnAcc_NonZero_Accuracy_GatherTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_NonZero_Accuracy_GatherTest, NonZero_Gather_1D_Int32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  std::vector<Ort::Value> expected, actual;
  ASSERT_NO_FATAL_FAILURE(RunNonZeroAccuracy(GetNonZeroGatherSpec(), BuildNonZeroGatherModel,
                                             AssertNonZeroGatherGraph, expected, actual, 3,
                                             /*skip_fp16_on_linux_arm64=*/false));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  const std::vector<std::vector<int32_t>> values{{10, 20, 30, 40, 50}, {100, 200, 300, 400, 500}};
  for (size_t output = 1; output < 3; ++output) {
    const auto expected_info = expected[output].GetTensorTypeAndShapeInfo();
    const auto actual_info = actual[output].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(expected_info.GetShape(), (std::vector<int64_t>{5}));
    ASSERT_EQ(actual_info.GetShape(), expected_info.GetShape());
    ASSERT_EQ(expected_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    ASSERT_EQ(actual_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    const auto* exp_data = expected[output].GetTensorData<int32_t>();
    const auto* act_data = actual[output].GetTensorData<int32_t>();
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(act_data[i], exp_data[i]) << "Gather output " << output << " index " << i;
      EXPECT_EQ(act_data[i], values[output - 1][i]);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build on legacy HTP platforms
