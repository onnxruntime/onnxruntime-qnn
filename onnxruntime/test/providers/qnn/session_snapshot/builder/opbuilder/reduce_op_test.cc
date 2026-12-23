// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<ReduceSpec> GetReduceMaxSessionSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (std::string(spec.name) == "ReduceMaxU8Opset18") result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSpec> GetReduceSumSessionSpecs() {
  std::vector<ReduceSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (std::string(spec.name) == "ReduceSumU8Opset13") result.push_back(spec);
  }
  return result;
}

template <typename QType>
void RunReduceQDQSessionSnapshot(const ReduceSpec& spec) {
  auto options = MakeReduceHtpProviderOptions(spec);
  // Preserve the legacy/Accuracy default before CPU reference or session preparation.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  std::vector<QuantParams<QType>> output_params;
  const auto build_float = BuildReduceFp32Model(spec);
  const auto build_qdq = BuildReduceQDQModel<QType>(spec);
  auto build = [&](ModelTestBuilder& model) {
    // Same maintained CPU reference and output calibration as TestQDQModelAccuracy.
    ModelTestBuilder reference;
    build_float(reference);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}}) {
      auto* opset = reference.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    reference.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string serialized;
    ASSERT_TRUE(reference.model_.SerializeToString(&serialized));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(serialized, "reduce_session_float_reference", reference.feeds_, outputs);
    ASSERT_EQ(outputs.size(), spec.shared_axes ? 2u : 1u);
    for (const auto& output : outputs) {
      const auto info = output.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      output_params.push_back(GetDataQuantParams<QType>(
          gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
    }
    build_qdq(model, output_params);
  };
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceInput(spec));
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "session_snapshot/builder/opbuilder/reduce",
                            [&](const nlohmann::json& graph) {
                              AssertReduceQDQGraph(graph, spec, input_params, output_params);
                            });
}

}  // namespace

class QnnSnapshot_ReduceMax_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceMax_SessionTest, Case) { RunReduceQDQSessionSnapshot<uint8_t>(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_SessionTest, ::testing::ValuesIn(GetReduceMaxSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSum_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSum_SessionTest, Case) { RunReduceQDQSessionSnapshot<uint8_t>(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_SessionTest, ::testing::ValuesIn(GetReduceSumSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSumEnhancement_SessionTest : public QnnHTPBackendTests,
                                                     public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSumEnhancement_SessionTest, Case) { RunReduceQDQSessionSnapshot<uint8_t>(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSumEnhancement_SessionTest, ::testing::ValuesIn(kReduceSumEnhancementSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
