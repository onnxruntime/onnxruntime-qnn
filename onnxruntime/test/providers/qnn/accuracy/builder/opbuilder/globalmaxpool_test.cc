// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Accuracy tests paired with GlobalMaxPool session snapshots.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cstdint>
#include <string>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/pool_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QuantType>
void RunGlobalMaxPoolQDQAccuracy(const GlobalMaxPoolSpec& spec) {
  const auto qparams = MakePoolQuantization(GetTestInputQuantParams<QuantType>(MakeGlobalMaxPoolInput(spec)));
  RunPoolQDQAccuracy(BuildGlobalMaxPoolFp32Model(spec), BuildGlobalMaxPoolQDQModel<QuantType>(spec),
                     MakePoolGraphContract(spec), qparams, qparams);
}

void RunGlobalMaxPoolAccuracy(const GlobalMaxPoolSpec& spec) {
  if (spec.data_type == GlobalMaxPoolDataType::UInt8) {
    RunGlobalMaxPoolQDQAccuracy<uint8_t>(spec);
  } else {
    RunGlobalMaxPoolQDQAccuracy<uint16_t>(spec);
  }
}

}  // namespace

class QnnAcc_GlobalMaxPool_AccuracyTest : public ::testing::TestWithParam<GlobalMaxPoolSpec> {};

TEST_P(QnnAcc_GlobalMaxPool_AccuracyTest, Case) {
  RunGlobalMaxPoolAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_GlobalMaxPool_AccuracyTest,
    ::testing::ValuesIn(kGlobalMaxPoolSpecs),
    [](const ::testing::TestParamInfo<GlobalMaxPoolSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
