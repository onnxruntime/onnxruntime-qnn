// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <numeric>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_lstm/statefullstm_utils.h"

namespace onnxruntime::test {
namespace {

TestInputDef<float> MakeStatefulLstmLSTMInput(const StatefulLstmSpec& spec, size_t slot) {
  const auto& shape = spec.input_shapes[slot];
  const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{});
  const float value = slot == 0 ? 0.25f : (slot == 1 ? 0.10f : 0.05f);
  return {shape, false, std::vector<float>(static_cast<size_t>(count), value)};
}

GetTestModelFn BuildStatefulLstmNumericalModel(const StatefulLstmSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    for (size_t i = 0; i < 3; ++i) MakeTestInput(builder, kStatefulLstmInputNames[i].c_str(), MakeStatefulLstmLSTMInput(spec, i));
    builder.MakeInput<bool>("slstm_reset", {}, {false});
    for (size_t i = 0; i < 3; ++i) builder.MakeOutput<float>(kStatefulLstmOutputNames[i].c_str(), {spec.output_shapes[i]});
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        builder.MakeStringAttribute("direction", "forward"), builder.MakeScalarAttribute("hidden_size", int64_t{4})};
    builder.AddNode("slstm_with_reset", "StatefulLstm", {"X", "W", "R", "", "", "", "", "", "slstm_reset"},
                    {"Y", "Y_h", "Y_c"}, kQtiAiswDomain, attrs);
  };
}

GetTestModelFn BuildLSTMReferenceModel(const StatefulLstmSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    for (size_t i = 0; i < 3; ++i) MakeTestInput(builder, kStatefulLstmInputNames[i].c_str(), MakeStatefulLstmLSTMInput(spec, i));
    const std::vector<int64_t> state_shape{1, 1, 4};
    MakeTestInput(builder, "initial_h", TestInputDef<float>(state_shape, false, std::vector<float>(4, 0.0f)));
    MakeTestInput(builder, "initial_c", TestInputDef<float>(state_shape, false, std::vector<float>(4, 0.0f)));
    for (size_t i = 0; i < 3; ++i) builder.MakeOutput<float>(kStatefulLstmOutputNames[i].c_str(), {spec.output_shapes[i]});
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        builder.MakeStringAttribute("direction", "forward"), builder.MakeScalarAttribute("hidden_size", int64_t{4})};
    builder.AddNode("lstm_reference", "LSTM", {"X", "W", "R", "", "", "initial_h", "initial_c", ""},
                    {"Y", "Y_h", "Y_c"}, "", attrs);
  };
}

void RunStatefulLstmNumericalAccuracy(const StatefulLstmSpec& spec) {
  QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulLstm requires HTP hardware; not supported on the x86_64 simulator.");
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  QnnScopedTempDir temporary;
  ProviderOptions options{{"backend_type", "htp"}, {"dump_json_qnn_graph", "1"}, {"json_qnn_graph_dir", temporary.path().string()}};
  // Two runs in one QNN session: reset=true then reset=false. The maintained
  // helper compares all outputs against CPU LSTM at absolute 1e-2 and copies
  // first QNN Y_h/Y_c into CPU initial_h/c before the second reference run.
  ASSERT_NO_FATAL_FAILURE(VerifyQnnStatefulRnnNumerics(BuildStatefulLstmNumericalModel(spec), BuildLSTMReferenceModel(spec),
                                                       "StatefulLSTM_Numerics", options, 13, "slstm_reset",
                                                       {"initial_h", "initial_c"}, 1e-2f));
  if (::testing::Test::HasFailure()) return;
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmSessionGraph(temporary.path(), spec));
}

}  // namespace

class QnnAcc_StatefulLstm_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_StatefulLstm_AccuracyTest, StatefulLSTM_Fp16_matches_standard_lstm_across_inferences) {
  RunStatefulLstmNumericalAccuracy(kStatefulLstmSpecs[13]);
}

}  // namespace onnxruntime::test
