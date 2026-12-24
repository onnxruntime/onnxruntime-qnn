// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_utils.h"

namespace onnxruntime::test {

namespace {

std::vector<ReduceMaxSpec> GetReduceMaxSessionSpecs() {
  std::vector<ReduceMaxSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (spec.session_snapshot) result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSumSpec> GetReduceSumSessionSpecs() {
  std::vector<ReduceSumSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (spec.session_snapshot) result.push_back(spec);
  }
  return result;
}

template <typename GraphCheck>
void RunReduceQDQSessionSnapshot(const GetTestModelFn& build_float, const GetTestQDQModelFn<uint8_t>& build_qdq,
                                 const ProviderOptions& options, int opset_version, const char* case_id,
                                 size_t output_count, GraphCheck check_graph) {
  // Preserve the legacy/Accuracy default before CPU reference or session preparation.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  std::vector<QuantParams<uint8_t>> output_params;
  auto build = [&](ModelTestBuilder& model) {
    // Same maintained CPU reference and output calibration as TestQDQModelAccuracy.
    ModelTestBuilder reference;
    build_float(reference);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset_version}, {kMSDomain, 1}}) {
      auto* opset = reference.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    reference.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string serialized;
    ASSERT_TRUE(reference.model_.SerializeToString(&serialized));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(serialized, "reduce_session_float_reference", reference.feeds_, outputs);
    ASSERT_EQ(outputs.size(), output_count);
    for (const auto& output : outputs) {
      const auto info = output.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      output_params.push_back(GetDataQuantParams<uint8_t>(
          gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
    }
    build_qdq(model, output_params);
  };
  AssertSessionSnapshotJson(build, options, opset_version, case_id, "session_snapshot/builder/opbuilder/reduce",
                            [&](const nlohmann::json& graph) {
                              check_graph(graph, output_params);
                            });
}

}  // namespace

class QnnSnapshot_ReduceMax_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceMaxSpec> {};
TEST_P(QnnSnapshot_ReduceMax_SessionTest, Case) {
  const auto& spec = GetParam();
  RunReduceQDQSessionSnapshot(BuildReduceMaxFp32Model(spec), BuildReduceMaxQDQModel<uint8_t>(spec),
                              MakeReduceMaxProviderOptions(), spec.opset, spec.case_id, 1u,
                              [&](const auto& graph, const auto& output_params) {
                                const auto input_params = GetTestInputQuantParams<uint8_t>(MakeReduceMaxInput(spec));
                                AssertReduceMaxQDQGraph(graph, spec, input_params, output_params);
                              });
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_SessionTest, ::testing::ValuesIn(GetReduceMaxSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceMaxSpec>& info) { return std::string(info.param.case_id); });

class QnnSnapshot_ReduceSum_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSumSpec> {};
TEST_P(QnnSnapshot_ReduceSum_SessionTest, Case) {
  const auto& spec = GetParam();
  RunReduceQDQSessionSnapshot(BuildReduceSumFp32Model(spec), BuildReduceSumQDQModel<uint8_t>(spec),
                              MakeReduceSumProviderOptions(spec), spec.opset, spec.case_id, spec.shared_axes ? 2u : 1u,
                              [&](const auto& graph, const auto& output_params) {
                                const auto input_params = GetTestInputQuantParams<uint8_t>(MakeReduceSumInput(spec));
                                AssertReduceSumQDQGraph(graph, spec, input_params, output_params);
                              });
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_SessionTest, ::testing::ValuesIn(GetReduceSumSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceSumSpec>& info) { return std::string(info.param.case_id); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
