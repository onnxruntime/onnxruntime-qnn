// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <cmath>
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "test/providers/qnn/infra/inverse_test_utils.h"

namespace onnxruntime {
namespace test {

// Inherit the legacy fixture: HTP availability/error and platform-query
// behavior must remain identical, including shared helper-default skips.
class QnnAcc_Inverse_AccuracyTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<InverseSpec> {};

TEST_P(QnnAcc_Inverse_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const auto input = MakeInverseInput(spec);
  if (spec.qdq) {
    RunQDQInverseOpTest<uint8_t>(input, {}, ExpectedEPNodeAssignment::All, InverseQdqTolerance(spec));
  } else {
    RunInverseTest<float>({input}, {}, ExpectedEPNodeAssignment::All, 1e-3f, "htp");
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Inverse_AccuracyTest,
    ::testing::ValuesIn([] {
      auto specs = kInverseFp32Specs;
      specs.insert(specs.end(), kInverseQdqSpecs.begin(), kInverseQdqSpecs.end());
      return specs;
    }()),
    [](const ::testing::TestParamInfo<InverseSpec>& info) { return std::string(info.param.name); });

class QnnAcc_Inverse_EnhancementTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_Inverse_EnhancementTest, MixedDeterminantsIndependentBatches) {
  // det=-2 and det=10; these independent inverses catch sign/order errors
  // and accidental reuse/broadcast of the first batch's determinant.
  std::vector<float> data{1.f, 2.f, 3.f, 4.f, 4.f, 1.f, 2.f, 3.f};
  const std::vector<int64_t> shape{2, 2, 2};
  const std::vector<float> expected{-2.f, 1.f, 1.5f, -0.5f, 0.3f, -0.1f, -0.2f, 0.4f};
  std::function<void(const Ort::Session&)> check = [data, shape, expected](const Ort::Session& session) mutable {
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), shape.data(), shape.size());
    const char* input_names[] = {"input_defs_1_0"};
    const char* output_names[] = {"Y"};
    const OrtValue* input_values[] = {input};
    OrtValue* raw_output = nullptr;
    Ort::ThrowOnError(Ort::GetApi().Run(session, nullptr, input_names, input_values, 1, output_names, 1, &raw_output));
    Ort::Value output{raw_output};
    ASSERT_NE(raw_output, nullptr);
    const auto info = output.GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(info.GetShape(), shape);
    ASSERT_EQ(info.GetElementCount(), expected.size());
    const float* actual = output.GetTensorData<float>();
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_TRUE(std::isfinite(actual[i])) << i;
      EXPECT_NEAR(actual[i], expected[i], 1e-3f) << i;
    }
  };
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"soc_model", std::to_string(QNN_SOC_MODEL_SM8350)}};
  RunQnnModelTest(BuildOpTestCase<float>("Inverse_node", "Inverse", {TestInputDef<float>(shape, false, data)}, {}, {}, kMSDomain),
                  options, 13, EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3f), &check});
}

}  // namespace test
}  // namespace onnxruntime

#endif  // Accuracy and legacy HTP compile gates
