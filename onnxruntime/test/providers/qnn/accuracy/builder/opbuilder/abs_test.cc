// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// CPU-reference accuracy and full-assignment contracts for quantized Abs.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <cstdint>
#include <string>
#include <type_traits>

#include "gtest/gtest.h"

#include "test/providers/qnn/infra/specs/builder/opbuilder/abs_specs.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QuantType>
void RunAbsAccuracy(const AbsSpec& spec) {
  const TestInputDef<float> input{spec.shape, false, spec.input_data};
  ProviderOptions options;
  options["backend_type"] = "htp";
  options["offload_graph_io_quantization"] = "0";
  // Use the legacy builders and defaults, including CPU F32 output calibration,
  // QDQ tolerance and the Linux ARM64 <= V68 skip policy.
  TestQDQModelAccuracy(
      BuildOpTestCase<float>("Abs_node", "Abs", {input}, {}, {}),
      BuildQDQOpTestCase<QuantType>("Abs_node", "Abs", {input}, {}, {}, kOnnxDomain,
                                    /*use_contrib_qdq=*/std::is_same_v<QuantType, uint16_t>),
      options, /*opset_version=*/13, ExpectedEPNodeAssignment::All);
}

}  // namespace

// Preserve the legacy fixture's backend/platform setup before helper skips.
class QnnAcc_Abs_AccuracyTest : public QnnHTPBackendTests,
                                public ::testing::WithParamInterface<AbsSpec> {};

TEST_P(QnnAcc_Abs_AccuracyTest, MatchesCpuWithFullAssignment) {
  if (GetParam().data_type == AbsDataType::UInt16) {
    RunAbsAccuracy<uint16_t>(GetParam());
  } else {
    RunAbsAccuracy<uint8_t>(GetParam());
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Abs_AccuracyTest, ::testing::ValuesIn(kAbsSpecs),
    [](const ::testing::TestParamInfo<AbsSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // nonminimal accuracy build on Linux or ARM64/ARM64EC
