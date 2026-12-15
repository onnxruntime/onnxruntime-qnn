// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <string>
#include <vector>

#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_accuracy_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_graph_assertions.h"

namespace onnxruntime {
namespace test {

class QnnAcc_NonZero_AccuracyTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<NonZeroSpec> {};

TEST_P(QnnAcc_NonZero_AccuracyTest, Case) {
  const auto& spec = GetParam();
  std::vector<Ort::Value> expected, actual;
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  RunNonZeroAccuracy(spec, BuildNonZeroModelFn(spec), check, expected, actual);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_NonZero_AccuracyTest, ::testing::ValuesIn(GetNonZeroParitySpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

class QnnAcc_NonZero_Accuracy_EnhancementTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_NonZero_Accuracy_EnhancementTest, NonZero_NegativeAndSignedZero) {
  const auto& spec = GetNonZeroSignedZeroSpec();
  std::vector<Ort::Value> expected, actual;
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  ASSERT_NO_FATAL_FAILURE(RunNonZeroAccuracy(spec, BuildNonZeroModelFn(spec), check, expected, actual));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  const auto* indices = actual[0].GetTensorData<int64_t>();
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(indices[1], 2);
  EXPECT_EQ(indices[2], 4);
}

class QnnAcc_NonZero_Accuracy_FallbackTest : public QnnHTPBackendTests {};

// No QNN graph is generated for a rejection: verify assignment None and the
// actual CPU fallback rather than creating an artificial Snapshot partner.
TEST_F(QnnAcc_NonZero_Accuracy_FallbackTest, NonZero_DynamicOutputShape_Negative) {
  const auto& spec = GetNonZeroDynamicOutputSpec();
  std::vector<Ort::Value> expected, actual;
  RunNonZeroAccuracy(spec, BuildNonZeroModelFn(spec), {}, expected, actual);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build on legacy HTP platforms
