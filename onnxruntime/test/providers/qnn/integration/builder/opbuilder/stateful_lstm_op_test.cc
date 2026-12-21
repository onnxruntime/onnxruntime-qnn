// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <numeric>
#include <type_traits>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_lstm/statefullstm_utils.h"

namespace onnxruntime::test {
namespace {

TestInputDef<float> MakeStatefulLstmInput(const StatefulLstmSpec& spec, size_t slot) {
  const auto& shape = spec.input_shapes[slot];
  if (spec.literal_inputs) {
    const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{});
    const float value = slot == 0 ? 0.25f : (slot == 1 ? 0.10f : 0.05f);
    return {shape, false, std::vector<float>(static_cast<size_t>(count), value)};
  }
  return {shape, false, -1.0f, 1.0f};
}

void DeclareStatefulLstmValueInfo(ModelTestBuilder& builder, const std::string& name,
                                  const std::vector<int64_t>& shape) {
  auto* info = builder.model_.mutable_graph()->add_value_info();
  info->set_name(name);
  auto* tensor = info->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  for (int64_t dim : shape) tensor->mutable_shape()->add_dim()->set_dim_value(dim);
}

template <typename InputType>
void BuildStatefulLstmModelGraph(ModelTestBuilder& builder, const StatefulLstmSpec& spec) {
  constexpr bool half = std::is_same_v<InputType, Ort::Float16_t>;
  constexpr bool qdq = std::is_same_v<InputType, uint8_t> || std::is_same_v<InputType, uint16_t>;
  std::vector<std::string> inputs;
  // ModelTestBuilder owns the maintained default_random_engine seeded with 2345.
  // Preserve original shared-engine call order and per-float half conversion.
  for (size_t i = 0; i < std::min(spec.input_count, size_t{8}); ++i) {
    if (spec.input_shapes[i].empty()) {
      inputs.emplace_back("");
      continue;
    }
    const auto def = MakeStatefulLstmInput(spec, i);
    const auto& name = kStatefulLstmInputNames[i];
    if constexpr (half) {
      MakeTestInput(builder, name.c_str(), ConvertToFP16InputDef(def));
      inputs.push_back(name);
    } else {
      MakeTestInput(builder, name.c_str(), def);
      if constexpr (qdq) {
        const auto params = GetTestInputQuantParams<InputType>(def);
        inputs.push_back(AddQDQNodePair<InputType>(builder, "qdq_" + name, name, params.scale, params.zero_point));
      } else {
        inputs.push_back(name);
      }
    }
  }
  if (spec.has_reset) {
    builder.MakeInput<bool>("slstm_reset", {}, {false});
    inputs.push_back("slstm_reset");
  }
  std::vector<std::string> outputs;
  for (size_t i = 0; i < 3; ++i) {
    if (!spec.active_outputs[i]) {
      outputs.emplace_back("");
      continue;
    }
    const auto& name = kStatefulLstmOutputNames[i];
    if constexpr (half) {
      builder.MakeOutput<Ort::Float16_t>(name.c_str(), {spec.output_shapes[i]});
      outputs.push_back(name);
    } else if constexpr (qdq) {
      outputs.push_back("lstm_" + name);
      DeclareStatefulLstmValueInfo(builder, outputs.back(), spec.output_shapes[i]);
    } else {
      builder.MakeOutput<float>(name.c_str(), {spec.output_shapes[i]});
      outputs.push_back(name);
    }
  }
  if (spec.input_forget != 0) outputs.resize(1);  // Original rejected model has only Y.
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      builder.MakeStringAttribute("direction", spec.direction), builder.MakeScalarAttribute("hidden_size", int64_t{4})};
  if (spec.six_activations) attrs.push_back(MakeAttribute("activations", gsl::span<const std::string>(kStatefulLstmActivations)));
  if (spec.input_forget != 0) attrs.push_back(builder.MakeScalarAttribute("input_forget", spec.input_forget));
  builder.AddNode(spec.node_name, "StatefulLstm", inputs, outputs, kQtiAiswDomain, attrs);
  if constexpr (qdq) {
    // Preserve X-declared [-1,1] output parameters; no CPU output calibration.
    const auto params = GetTestInputQuantParams<InputType>(MakeStatefulLstmInput(spec, 0));
    for (size_t i = 0; i < 3; ++i) {
      if (spec.active_outputs[i]) {
        AddQDQNodePairWithOutputAsGraphOutput<InputType>(builder, "qdq_" + kStatefulLstmOutputNames[i],
                                                         outputs[i], params.scale, params.zero_point);
      }
    }
  }
}

GetTestModelFn BuildStatefulLstmModel(const StatefulLstmSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    if (spec.kind == StatefulLstmDataKind::Fp16) {
      BuildStatefulLstmModelGraph<Ort::Float16_t>(builder, spec);
    } else {
      BuildStatefulLstmModelGraph<float>(builder, spec);
    }
  };
}

GetTestModelFn BuildStatefulLstmQDQModel(const StatefulLstmSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    if (spec.kind == StatefulLstmDataKind::QDQU8) {
      BuildStatefulLstmModelGraph<uint8_t>(builder, spec);
    } else {
      BuildStatefulLstmModelGraph<uint16_t>(builder, spec);
    }
  };
}

GetTestModelFn BuildStatefulLstmSharedMultiNodeModel() {
  return [](ModelTestBuilder& builder) {
    const auto params = QuantParams<uint8_t>::Compute(-1.0f, 1.0f);
    auto input = [&](const std::string& name, const std::vector<int64_t>& shape, float value) {
      const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{});
      MakeTestInput(builder, name.c_str(), TestInputDef<float>(shape, false, std::vector<float>(static_cast<size_t>(count), value)));
      return AddQDQNodePair<uint8_t>(builder, "qdq_" + name, name, params.scale, params.zero_point);
    };
    const auto x = input("first_X", {5, 1, 3}, 0.25f);
    const auto w = input("first_W", {1, 16, 3}, 0.10f);
    const auto r = input("first_R", {1, 16, 4}, 0.05f);
    const auto second_w = input("second_W", {1, 16, 4}, 0.10f);
    const auto second_r = input("second_R", {1, 16, 4}, 0.05f);
    builder.MakeOutput<float>("first_Y_h", {std::vector<int64_t>{1, 1, 4}});
    builder.MakeOutput<float>("second_Y_h", {std::vector<int64_t>{1, 1, 4}});
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        builder.MakeStringAttribute("direction", "forward"), builder.MakeScalarAttribute("hidden_size", int64_t{4})};
    builder.AddNode("first_slstm", "StatefulLstm", {x, w, r, "", "", "", "", ""}, {"", "first_Y_h", ""}, kQtiAiswDomain, attrs);
    // first_Y_h is a produced graph output and the actual second X. It is not an initializer.
    builder.AddNode("second_slstm", "StatefulLstm", {"first_Y_h", second_w, second_r, "", "", "", "", ""},
                    {"", "second_Y_h", ""}, kQtiAiswDomain, attrs);
  };
}

void RunStatefulLstmIntegration(const StatefulLstmSpec& spec, bool multi_node = false) {
  const bool rejected = spec.input_forget != 0;
  if (!rejected) {
    QNN_SKIP_TEST_ON_LINUX_X86_64("qti_aisw StatefulLstm requires HTP hardware; not supported on the x86_64 simulator.");
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  }
  QnnScopedTempDir temporary;
  ProviderOptions options{{"backend_type", "htp"}};
  const bool qdq = spec.kind == StatefulLstmDataKind::QDQU8 || spec.kind == StatefulLstmDataKind::QDQU16;
  if (qdq || multi_node) options["offload_graph_io_quantization"] = "0";
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = temporary.path().string();
  const auto build = multi_node ? BuildStatefulLstmSharedMultiNodeModel()
                                : (qdq ? BuildStatefulLstmQDQModel(spec) : BuildStatefulLstmModel(spec));
  const std::string name = spec.name;
  if (name == "StatefulLSTM_Fp16_reset_restores_initial_state") {
    ASSERT_NO_FATAL_FAILURE(VerifyQnnStatefulResetBehavior(build, "StatefulLSTM_ResetBehavior", options, 13, "slstm_reset"));
  } else if (name == "StatefulLSTM_Fp16_omitted_reset_retains_state") {
    ASSERT_NO_FATAL_FAILURE(VerifyQnnStatefulResetBehavior(build, "StatefulLSTM_OmittedResetBehavior", options, 13, nullptr));
  } else {
    // Preserve the original custom-op factory/session contract. No CPU baseline
    // or inference is introduced for the eleven assignment-only positives.
    ModelTestBuilder helper;
    build(helper);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}, {kQtiAiswDomain, 1}}) {
      auto* opset = helper.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string model;
    ASSERT_TRUE(helper.model_.SerializeToString(&model));
    if (rejected) {
      EXPECT_THROW(VerifyQnnEpModelAssignment(model, "StatefulLSTM_QNN", options, ExpectedEPNodeAssignment::None), Ort::Exception);
      return;
    }
    ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model, "StatefulLSTM_QNN", options, ExpectedEPNodeAssignment::All));
  }
  if (::testing::Test::HasFailure()) return;
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmSessionGraph(temporary.path(), spec, multi_node));
}

}  // namespace

class QnnInteg_QtiAiswStatefulLstmTest : public QnnHTPBackendTests {};

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_sanity_forward) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[0]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_sanity_bidirectional) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[1]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_sanity_forward_wo_B) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[2]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_forward_Y_only) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[3]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_bidirectional_Y_h_only) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[4]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_QDQ_u8_sanity_forward) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[5]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_QDQ_u16_sanity_forward) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[6]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_QDQ_u8_bidirectional) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[7]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_QDQ_u16_bidirectional) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[8]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_bidir_6activations_accepted) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[9]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_input_forget_Unsupported) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[10]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_with_reset) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[11]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_reset_restores_initial_state) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[12]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_Fp16_omitted_reset_retains_state) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[14]);
}

TEST_F(QnnInteg_QtiAiswStatefulLstmTest, StatefulLSTM_QDQ_u8_NoOutputQ_Shared_MultiNode) {
  auto spec = kStatefulLstmSpecs[13];
  spec.name = "StatefulLSTM_QDQ_u8_NoOutputQ_Shared_MultiNode";
  spec.kind = StatefulLstmDataKind::QDQU8;
  spec.opset = 21;
  spec.has_reset = false;
  spec.input_count = 8;
  RunStatefulLstmIntegration(spec, true);
}

}  // namespace onnxruntime::test

#endif
