// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {
class QnnSnapshot_ReduceL2_Session_SharedAxesTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_ReduceL2_Session_SharedAxesTest, SharedAxesInitializer_TwoReductions) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  const auto& s = kReduceL2SharedAxesSpec.reduction;
  AssertSessionSnapshotJson(BuildReduceL2SharedAxesModel(), options, s.opset, s.name,
                            "", AssertReduceL2SharedAxesGraph, __FILE__);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
