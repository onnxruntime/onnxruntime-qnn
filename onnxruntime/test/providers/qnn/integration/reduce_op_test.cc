// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <cstdint>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"

namespace onnxruntime::test {

class QnnInteg_ReduceSum_PartitionTest : public QnnHTPBackendTests {};

// No QNN graph is generated for rank6. Component owns the real HTP validator
// rejection; this public session contract verifies the resulting CPU assignment.
TEST_F(QnnInteg_ReduceSum_PartitionTest, ReduceSumS8Opset13_Rank6_Unsupported) {
  const auto& spec = kReduceSumRank6Spec;
  const auto build_float = BuildReduceSumFp32Model(spec);
  const auto build_qdq = BuildReduceSumQDQModel<int8_t>(spec);
  // Preserve legacy's default V68 QDQ skip and None assignment check. The
  // maintained helper deliberately makes no numerical claim for None.
  TestQDQModelAccuracy<int8_t>(build_float, build_qdq, MakeReduceSumProviderOptions(spec), spec.opset,
                               ExpectedEPNodeAssignment::None, QDQTolerance());
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_M_ARM64) || defined(_M_ARM64EC))
