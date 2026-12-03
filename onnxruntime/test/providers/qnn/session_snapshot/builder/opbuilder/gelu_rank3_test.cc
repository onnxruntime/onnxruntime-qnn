// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/qnn_node_group/gelu_rank3_test_utils.h"

namespace onnxruntime {
namespace test {
class QnnSnapshot_Gelu_IRSessionTest : public QnnIRBackendTests {};
TEST_F(QnnSnapshot_Gelu_IRSessionTest, Rank3GeluWithTransposeConsumerIsFlattened) {
  gelu_test::RunRank3GeluWithTransposeConsumerIsFlattened(true);
}
TEST_F(QnnSnapshot_Gelu_IRSessionTest, Rank3GeluWithoutTransposeConsumerIsNotFlattened) {
  gelu_test::RunRank3GeluWithoutTransposeConsumerIsNotFlattened(true);
}
}  // namespace test
}  // namespace onnxruntime
#endif
