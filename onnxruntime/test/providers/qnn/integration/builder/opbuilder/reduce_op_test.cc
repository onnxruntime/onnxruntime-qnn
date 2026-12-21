// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {

class QnnInteg_ReduceSum_PartitionTest : public QnnHTPBackendTests {};

// No QNN graph is generated for rank6. Component owns the real HTP validator
// rejection; this public session contract verifies the resulting CPU assignment.
TEST_F(QnnInteg_ReduceSum_PartitionTest, Rank6FallsBackToCpu) {
  const auto& spec = kReduceSumRank6Spec;
  GetTestModelFn build_float = [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceInput(spec));
    model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    model.MakeOutput("output");
    model.AddNode("reduce", spec.op_type, {"input", "axes"}, {"output"}, "", MakeReduceAttributes(spec));
  };
  GetTestQDQModelFn<int8_t> build_qdq = [spec](ModelTestBuilder& model,
                                               std::vector<QuantParams<int8_t>>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    const auto input = MakeReduceInput(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<int8_t>(input);
    const auto qdq_input = AddQDQNodePair<int8_t>(model, "qdq_in", "input", params.scale, params.zero_point);
    model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
    model.AddNode("reduce", spec.op_type, {qdq_input, "axes"}, {"reduce_out"}, "", MakeReduceAttributes(spec));
    AddQDQNodePairWithOutputAsGraphOutput<int8_t>(model, "qdq_out", "reduce_out",
                                                  output_params[0].scale, output_params[0].zero_point);
  };
  // Preserve legacy's default V68 QDQ skip and None assignment check. The
  // maintained helper deliberately makes no numerical claim for None.
  TestQDQModelAccuracy<int8_t>(build_float, build_qdq, MakeReduceHtpProviderOptions(spec), spec.opset,
                               ExpectedEPNodeAssignment::None, QDQTolerance());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal executing HTP platforms
