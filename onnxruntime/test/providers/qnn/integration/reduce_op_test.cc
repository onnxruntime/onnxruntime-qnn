// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"

namespace onnxruntime::test {

class QnnInteg_ReduceSum_Integration_HTPTest : public QnnHTPBackendTests {};

// No QNN graph is generated for rank6. Component owns the real HTP validator
// rejection; this public session contract verifies the resulting CPU assignment.
TEST_F(QnnInteg_ReduceSum_Integration_HTPTest, ReduceSumS8Opset13_Rank6_Unsupported) {
  const auto& spec = kReduceSumRank6Spec;
  auto options = MakeReduceSumProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", int8_t);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  TryEnableQNNSaver(options);

  // Reducing the singleton last dimension preserves the input range, so the
  // output calibration is identical to the legacy float reference.
  std::vector<QuantParams<int8_t>> output_params{GetTestInputQuantParams<int8_t>(MakeReduceSumInput(spec))};
  const auto build_qdq = BuildReduceSumQDQModel<int8_t>(spec);
  std::unique_ptr<ModelAndBuilder> model;
  ASSERT_NO_FATAL_FAILURE(CreateModelInMemory(
      model, [&](ModelTestBuilder& builder) { build_qdq(builder, output_params); }, spec.opset));
  VerifyQnnEpModelAssignment(model->model_data, spec.case_id, options, ExpectedEPNodeAssignment::None);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_M_ARM64) || defined(_M_ARM64EC))
