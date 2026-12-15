// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/gather/gather_graph_assertions.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_NonZero_Session_GatherTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_NonZero_Session_GatherTest, NonZero_Gather_1D_Int32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = GetNonZeroGatherSpec();
  AssertSessionSnapshotJson(BuildNonZeroGatherModel, NonZeroHtpProviderOptions(), spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/gather", AssertNonZeroGatherGraph);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build on legacy HTP platforms
