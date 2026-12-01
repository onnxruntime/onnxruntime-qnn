// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/add_models.h"

namespace onnxruntime {
namespace test {

class QnnAcc_Add_AccuracyTest : public QnnHTPBackendTests,
                                public ::testing::WithParamInterface<AddSpec> {};

TEST_P(QnnAcc_Add_AccuracyTest, Case) {
  const auto& spec = GetParam();
  const auto options = AddProviderOptions(spec);
  if (spec.scenario == AddScenario::FP64) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    RunQnnModelTest(WithAddSetupEvidence(BuildAddFloatModel(spec), spec.opset), options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3)});
  } else if (spec.scenario == AddScenario::U16 || spec.scenario == AddScenario::ExplicitConvert) {
    TestQDQModelAccuracy(WithAddSetupEvidence(BuildAddFloatModel(spec), spec.opset), WithAddQDQSetupEvidence<uint16_t>(BuildAddQDQModel<uint16_t>(spec), spec.opset), options, spec.opset,
                         ExpectedEPNodeAssignment::All);
  } else {
    // Some means at least one QNN node, not a guarantee that Add falls back.
    // Same-width signedness is deliberately left to backend validation.
    const auto assignment = spec.scenario == AddScenario::MixedSignedness
                                ? ExpectedEPNodeAssignment::Some
                                : ExpectedEPNodeAssignment::All;
    TestQDQModelAccuracy(WithAddSetupEvidence(BuildAddFloatModel(spec), spec.opset), WithAddQDQSetupEvidence<uint8_t>(BuildAddQDQModel<uint8_t>(spec), spec.opset), options, spec.opset, assignment);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Add_AccuracyTest, ::testing::ValuesIn(kAddSpecs),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
