// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reciprocal/reciprocal_utils.h"

namespace onnxruntime {
namespace test {
namespace {

inline GetTestModelFn BuildReciprocalFp16Model(const ReciprocalSpec& spec) {
  const auto input = MakeReciprocalInputs(spec)[0];
  return BuildOpTestCase<Ort::Float16_t>("Reciprocal_node", "Reciprocal", {ConvertToFP16InputDef(input)}, {}, {});
}

}  // namespace

class QnnAcc_Reciprocal_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<ReciprocalSpec> {};

TEST_P(QnnAcc_Reciprocal_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const std::string mode = spec.mode;
  auto options = MakeReciprocalProviderOptions(spec);
  if (mode == "u8") {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const auto f32 = BuildReciprocalFp32Model(spec);
  RunAccuracyWithQnnGraphAssertions(options, [&](const ProviderOptions& qnn_options) {
    if (mode == "float32") {
      RunQnnModelTest(f32, qnn_options, spec.opset,
                      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5)});
    } else if (mode == "float16") {
      TestFp16ModelAccuracy(f32, BuildReciprocalFp16Model(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All);
    } else TestQDQModelAccuracy(f32, BuildReciprocalQDQModel<uint8_t>(spec), qnn_options, spec.opset, ExpectedEPNodeAssignment::All); }, [&spec](const nlohmann::json& graph) { AssertReciprocalGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Reciprocal_AccuracyTest, ::testing::ValuesIn(kReciprocalSpecs),
    [](const ::testing::TestParamInfo<ReciprocalSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
