// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Accuracy tests paired with AveragePool-family session snapshots.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cstdint>
#include <optional>
#include <string>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/pool_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void RunAveragePoolAccuracy(const AveragePoolSpec& spec) {
  const auto build_fp32 = BuildAveragePoolFp32Model(spec);
  const auto expected = MakePoolGraphContract(spec);
  if (spec.data_type == AveragePoolDataType::Float) {
    RunPoolFp32Accuracy(build_fp32, expected, spec.expect_single_qnn_subgraph);
    return;
  }

  const auto input = MakePoolQuantization(GetTestInputQuantParams<uint8_t>(MakeAveragePoolInput(spec)));
  std::optional<PoolQuantization> output;
  RunPoolQDQAccuracy(build_fp32, BuildAveragePoolQDQModel(spec, output), expected, input, output);
}

}  // namespace

class QnnAcc_AveragePool_AccuracyTest : public ::testing::TestWithParam<AveragePoolSpec> {};

TEST_P(QnnAcc_AveragePool_AccuracyTest, Case) {
  RunAveragePoolAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_AveragePool_AccuracyTest,
    ::testing::ValuesIn(kAveragePoolSpecs),
    [](const ::testing::TestParamInfo<AveragePoolSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
