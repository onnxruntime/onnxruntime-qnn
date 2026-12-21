// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"
#include "test/unittest_util/qdq_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

// Scenario construction stays local to this tier; only input/settings/assertions are shared.
GetTestModelFn BuildReduceFp32Model(const ReduceSpec& spec) {
  return [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceInput(spec));
    std::vector<std::string> inputs{"input"};
    if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.MakeOutput("output");
    model.AddNode("reduce", spec.op_type, inputs, {"output"}, "", MakeReduceAttributes(spec));
    if (spec.shared_axes) {
      model.MakeOutput("output_peer");
      model.AddNode("reduce_peer", spec.op_type, inputs, {"output_peer"}, "", MakeReduceAttributes(spec, true));
    }
  };
}

template <typename QType>
GetTestQDQModelFn<QType> BuildReduceQDQModel(const ReduceSpec& spec) {
  return [spec](ModelTestBuilder& model, std::vector<QuantParams<QType>>& output_params) {
    ASSERT_EQ(output_params.size(), spec.shared_axes ? 2u : 1u);
    const auto input = MakeReduceInput(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<QType>(input);
    const auto qdq_input = AddQDQNodePair<QType>(model, "qdq_in", "input", params.scale, params.zero_point);
    std::vector<std::string> inputs{qdq_input};
    if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.AddNode("reduce", spec.op_type, inputs, {"reduce_out"}, "", MakeReduceAttributes(spec));
    AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out", "reduce_out",
                                                 output_params[0].scale, output_params[0].zero_point);
    if (spec.shared_axes) {
      model.AddNode("reduce_peer", spec.op_type, inputs, {"reduce_out_peer"}, "", MakeReduceAttributes(spec, true));
      AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out_peer", "reduce_out_peer",
                                                   output_params[1].scale, output_params[1].zero_point);
    }
  };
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
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name, "",
                            [&](const nlohmann::json& graph) {
                              AssertReduceQDQGraph(graph, spec, input_params, output_params);
                            });
}

void RunReduceSessionSnapshot(const ReduceSpec& spec) {
  if (spec.profile == ReduceProfile::Fp32AsFp16) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    auto options = MakeReduceHtpProviderOptions(spec);
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
    AssertSessionSnapshotJson(BuildReduceFp32Model(spec), options, spec.opset, spec.name, "",
                              [&](const nlohmann::json& graph) { AssertReduceGraph(graph, spec, 0x0232u); });
  } else if (spec.profile == ReduceProfile::S8) {
    RunReduceQDQSessionSnapshot<int8_t>(spec);
  } else {
    RunReduceQDQSessionSnapshot<uint8_t>(spec);
  }
}

}  // namespace

class QnnSnapshot_ReduceMax_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceMax_SessionTest, Case) { RunReduceSessionSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_SessionTest, ::testing::ValuesIn(kReduceMaxHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSum_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSum_SessionTest, Case) { RunReduceSessionSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_SessionTest, ::testing::ValuesIn(kReduceSumHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceSumEnhancement_SessionTest : public QnnHTPBackendTests,
                                                     public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnSnapshot_ReduceSumEnhancement_SessionTest, Case) { RunReduceSessionSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSumEnhancement_SessionTest, ::testing::ValuesIn(kReduceSumEnhancementSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal focused tier build
