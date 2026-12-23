// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Session-level snapshot tests for MaxPool.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/pool_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QuantType>
void RunMaxPoolQDQSessionSnapshot(const MaxPoolSpec& spec) {
  const auto build_qdq = BuildMaxPoolQDQModel<QuantType>(spec);
  const GetTestModelFn build = [&build_qdq](ModelTestBuilder& builder) {
    std::vector<QuantParams<QuantType>> output(1);
    build_qdq(builder, output);
  };
  const auto expected = MakePoolGraphContract(spec);
  const auto qparams = MakePoolQuantization(GetTestInputQuantParams<QuantType>(MakeMaxPoolInput(spec)));
  AssertSessionSnapshotJson(build, MakePoolProviderOptions(), 18, spec.name, "",
                            [&](const auto& graph) { AssertPoolGraph(graph, expected, qparams, qparams); });
}

void RunMaxPoolSessionSnapshot(const MaxPoolSpec& spec) {
  if (spec.data_type == MaxPoolDataType::Float) {
    // The rank-3 FP32 reshape-fusion path is not supported on HTP V68.
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
    const auto expected = MakePoolGraphContract(spec);
    AssertSessionSnapshotJson(BuildMaxPoolFp32Model(spec), MakePoolProviderOptions(), 18, spec.name, "",
                              [&](const auto& graph) { AssertPoolGraph(graph, expected); });
    return;
  }
  if (spec.data_type == MaxPoolDataType::UInt8) {
    RunMaxPoolQDQSessionSnapshot<uint8_t>(spec);
  } else {
    RunMaxPoolQDQSessionSnapshot<uint16_t>(spec);
  }
}

}  // namespace

class QnnSnapshot_MaxPool_SessionTest : public ::testing::TestWithParam<MaxPoolSpec> {};

TEST_P(QnnSnapshot_MaxPool_SessionTest, Case) {
  RunMaxPoolSessionSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_MaxPool_SessionTest,
    ::testing::ValuesIn(kMaxPoolSpecs),
    [](const ::testing::TestParamInfo<MaxPoolSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
