// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Accuracy tests paired with MaxPool session snapshots.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cstdint>
#include <string>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/pool_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QuantType>
void RunMaxPoolQDQAccuracy(const MaxPoolSpec& spec, QDQTolerance tolerance) {
  const auto qparams = MakePoolQuantization(GetTestInputQuantParams<QuantType>(MakeMaxPoolInput(spec)));
  RunPoolQDQAccuracy(BuildMaxPoolFp32Model(spec), BuildMaxPoolQDQModel<QuantType>(spec),
                     MakePoolGraphContract(spec), qparams, qparams, tolerance);
}

void RunMaxPoolAccuracy(const MaxPoolSpec& spec) {
  if (spec.data_type == MaxPoolDataType::Float) {
    RunPoolFp32Accuracy(BuildMaxPoolFp32Model(spec), MakePoolGraphContract(spec),
                        spec.expect_single_qnn_subgraph);
    return;
  }

  const QDQTolerance tolerance = spec.qdq_tolerance == 0.0f
                                     ? QDQTolerance()
                                     : QDQTolerance(spec.qdq_tolerance);
  if (spec.data_type == MaxPoolDataType::UInt8) {
    RunMaxPoolQDQAccuracy<uint8_t>(spec, tolerance);
  } else {
    RunMaxPoolQDQAccuracy<uint16_t>(spec, tolerance);
  }
}

}  // namespace

class QnnAcc_MaxPool_AccuracyTest : public ::testing::TestWithParam<MaxPoolSpec> {};

TEST_P(QnnAcc_MaxPool_AccuracyTest, Case) {
  RunMaxPoolAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_MaxPool_AccuracyTest,
    ::testing::ValuesIn(kMaxPoolSpecs),
    [](const ::testing::TestParamInfo<MaxPoolSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
