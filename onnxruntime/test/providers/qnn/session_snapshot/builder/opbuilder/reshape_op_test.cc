// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_utils.h"

namespace onnxruntime {
namespace test {

namespace {

template <typename QType>
GetTestModelFn BuildFlattenQDQSessionModel(const FlattenSpec& spec) {
  const auto input = MakeFlattenInput(spec);
  const auto build = BuildFlattenQDQModel<QType>(spec, input);
  // Flatten only reshapes the values, so its float CPU reference extrema
  // are the deterministic input extrema used here for output calibration.
  const auto values = MakeRandomFloatInput(spec.input_shape, spec.input_data);
  const auto params = GetDataQuantParams<QType>(gsl::span<const float>(values.data(), values.size()));
  return [build, params](ModelTestBuilder& builder) {
    std::vector<QuantParams<QType>> output_qparams{params};
    build(builder, output_qparams);
  };
}

}  // namespace

class QnnSnapshot_Flatten_SessionTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<FlattenSpec> {};

TEST_P(QnnSnapshot_Flatten_SessionTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  if (spec.profile == FlattenProfile::QdqU8GraphIO) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
    AssertSessionSnapshotJson([&spec](ModelTestBuilder& builder) { BuildFlattenQDQU8GraphIOModel(builder, spec); },
                              options, 13, spec.name, "session_snapshot/builder/opbuilder/flatten",
                              [&spec](const nlohmann::json& graph) { AssertFlattenGraph(graph, spec, "X", "Y"); });
    return;
  }
  // These cases now compile a real QDQ session rather than a mock graph.
  // Match the paired Accuracy helper's Linux ARM64 session eligibility.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ");
  const auto build = spec.profile == FlattenProfile::QdqU16 ? BuildFlattenQDQSessionModel<uint16_t>(spec)
                                                            : BuildFlattenQDQSessionModel<uint8_t>(spec);
  AssertSessionSnapshotJson(build, options, 13, spec.name, "snapshot/builder/opbuilder/flatten",
                            [&spec](const nlohmann::json& graph) { AssertFlattenGraph(graph, spec); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Flatten_SessionTest, ::testing::ValuesIn(MakeFlattenSessionSpecs()),
    [](const ::testing::TestParamInfo<FlattenSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
