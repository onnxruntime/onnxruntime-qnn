// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/add_graph_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {

// These multi-node contracts need the optimizer/partition path. Add's direct
// builder cannot prove Cast-FP64 lowering or preservation of an explicit QDQ bridge.
class QnnSnapshot_Add_SessionTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<AddSpec> {};

TEST_P(QnnSnapshot_Add_SessionTest, Case) {
  const auto& spec = GetParam();
  auto options = AddProviderOptions(spec);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  if (spec.scenario == AddScenario::FP64) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    AssertSessionSnapshotJson(BuildAddFloatModel(spec), options, spec.opset, spec.name,
                              "", __FILE__, AssertAddFP64SessionGraph);
  } else if (spec.scenario == AddScenario::ExplicitConvert) {
    const auto output_qparams = AddOutputQuantParams<uint16_t>(spec);
    const auto qdq_fn = BuildAddQDQModel<uint16_t>(spec);
    const GetTestModelFn build = [qdq_fn, output_qparams](ModelTestBuilder& builder) {
      std::vector<QuantParams<uint16_t>> qparams{output_qparams};
      qdq_fn(builder, qparams);
    };
    AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "", __FILE__,
                              [output_qparams](const nlohmann::json& graph) {
                                AssertAddExplicitConvertSessionGraph(graph, output_qparams);
                              });
  } else {
    const auto output_qparams = AddOutputQuantParams<uint8_t>(spec);
    const auto qdq_fn = BuildAddQDQModel<uint8_t>(spec);
    const GetTestModelFn build = [qdq_fn, output_qparams](ModelTestBuilder& builder) {
      std::vector<QuantParams<uint8_t>> qparams{output_qparams};
      qdq_fn(builder, qparams);
    };
    AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "", __FILE__,
                              [output_qparams](const nlohmann::json& graph) {
                                AssertAddStaticBroadcastSessionGraph(graph, output_qparams);
                              });
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Add_SessionTest, ::testing::Values(kAddExplicitConvert, kAddFP64, kAddStaticBroadcastU8),
    [](const ::testing::TestParamInfo<AddSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
