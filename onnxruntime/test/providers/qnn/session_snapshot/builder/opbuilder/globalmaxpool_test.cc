// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Session-level snapshot tests for GlobalMaxPool.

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
void RunGlobalMaxPoolQDQSessionSnapshot(const GlobalMaxPoolSpec& spec) {
  const auto build_qdq = BuildGlobalMaxPoolQDQModel<QuantType>(spec);
  const GetTestModelFn build = [&build_qdq](ModelTestBuilder& builder) {
    std::vector<QuantParams<QuantType>> output(1);
    build_qdq(builder, output);
  };
  const auto expected = MakePoolGraphContract(spec);
  const auto qparams = MakePoolQuantization(GetTestInputQuantParams<QuantType>(MakeGlobalMaxPoolInput(spec)));
  AssertSessionSnapshotJson(build, MakePoolProviderOptions(), 18, spec.name, "",
                            [&](const auto& graph) { AssertPoolGraph(graph, expected, qparams, qparams); });
}

void RunGlobalMaxPoolSessionSnapshot(const GlobalMaxPoolSpec& spec) {
  if (spec.data_type == GlobalMaxPoolDataType::UInt8) {
    RunGlobalMaxPoolQDQSessionSnapshot<uint8_t>(spec);
  } else {
    RunGlobalMaxPoolQDQSessionSnapshot<uint16_t>(spec);
  }
}

}  // namespace

class QnnSnapshot_GlobalMaxPool_SessionTest : public ::testing::TestWithParam<GlobalMaxPoolSpec> {};

TEST_P(QnnSnapshot_GlobalMaxPool_SessionTest, Case) {
  RunGlobalMaxPoolSessionSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_GlobalMaxPool_SessionTest,
    ::testing::ValuesIn(kGlobalMaxPoolSpecs),
    [](const ::testing::TestParamInfo<GlobalMaxPoolSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
