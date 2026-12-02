// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Legacy And is compiled on Linux and ARM64/ARM64EC. This focused suite also
// permits other hosts when Accuracy is enabled: bool setup is portable, while
// helper runtime skips and runner selection remain separate from compilation.
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <string>

#include "gtest/gtest.h"

#include "test/providers/qnn/infra/specs/builder/opbuilder/and_specs.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

class QnnAcc_And_AccuracyTest : public QnnHTPBackendTests,
                                public ::testing::WithParamInterface<AndSpec> {};

TEST_P(QnnAcc_And_AccuracyTest, Case) {
  const AndSpec& spec = GetParam();
  const auto build = BuildOpTestCase<bool>(
      "And_node", "And",
      {TestInputDef<bool>(spec.lhs_shape, false, spec.lhs_data),
       TestInputDef<bool>(spec.rhs_shape, spec.rhs_initializer, spec.rhs_data)},
      {}, {}, kOnnxDomain);
  // Keep legacy options, fixture and RunQnnModelTest defaults, including its
  // broad Linux ARM64/v68 gate. Bool output comparison is exact (EXPECT_EQ);
  // ElementwiseAbsoluteVerifier's float tolerance does not apply to bool.
  EPVerificationParams verification{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)};
  // Also prove nonempty assignment to And itself; All alone can be vacuous.
  const auto graph_verifier = CreateEPNodeAssignmentVerifier("QNNExecutionProvider", {"And_node"});
  verification.graph_verifier = &graph_verifier;
  RunQnnModelTest(build, {{"backend_type", "htp"}}, spec.opset, verification);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_And_AccuracyTest, ::testing::ValuesIn(kAndSpecs),
    [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
