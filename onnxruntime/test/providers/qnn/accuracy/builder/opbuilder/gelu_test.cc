// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "test/providers/qnn/qnn_node_group/gelu_scenario_utils.h"

namespace onnxruntime {
namespace test {
using namespace gelu_test;

class QnnAcc_Gelu_AccuracyTest : public QnnHTPBackendTests,
                                 public ::testing::WithParamInterface<GeluSpec> {};

TEST_P(QnnAcc_Gelu_AccuracyTest, Case) {
  const auto& spec = GetParam();
  if (spec.kind != GeluKind::Direct) {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
  GeluDumpDirectory directory;
  auto options = GeluProviderOptions(spec.kind == GeluKind::Direct);
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.path().string();
  const auto assignment = spec.fused ? ExpectedEPNodeAssignment::All : ExpectedEPNodeAssignment::Some;
  if (spec.quant == GeluQuant::U8) {
    TestQDQModelAccuracy(GeluFloatModel(spec), GeluQDQModel<uint8_t>(spec), options, GeluOpset(spec), assignment);
  } else if (spec.quant == GeluQuant::U16) {
    TestQDQModelAccuracy(GeluFloatModel(spec), GeluQDQModel<uint16_t>(spec), options, GeluOpset(spec), assignment);
  } else {
    // This also preserves the broad Linux ARM64 FP16-labelled helper skip.
    RunQnnModelTest(GeluFloatModel(spec), options, GeluOpset(spec),
                    EPVerificationParams{assignment, ElementwiseAbsoluteVerifier(spec.tolerance)});
  }
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  ASSERT_NO_FATAL_FAILURE(AssertGeluFusion(ReadGeluGraphs(directory.path()), spec.fused, spec.shape));
  WriteGeluSetupEvidence(spec);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Gelu_AccuracyTest, ::testing::ValuesIn(kGeluSpecs),
    [](const ::testing::TestParamInfo<GeluSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
