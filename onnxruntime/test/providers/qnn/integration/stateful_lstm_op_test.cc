// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <numeric>
#include <type_traits>

#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_lstm/stateful_lstm_utils.h"

namespace onnxruntime::test {
namespace {

void AddStatefulLstmValueInfo(ModelTestBuilder& builder, const std::string& name,
                              const std::vector<int64_t>& shape) {
  auto* info = builder.model_.mutable_graph()->add_value_info();
  info->set_name(name);
  auto* tensor = info->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  for (int64_t dim : shape) tensor->mutable_shape()->add_dim()->set_dim_value(dim);
}

template <typename InputType>
void BuildStatefulLstmModel(ModelTestBuilder& builder, const StatefulLstmSpec& spec) {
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
      AddStatefulLstmValueInfo(builder, outputs.back(), spec.output_shapes[i]);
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
      BuildStatefulLstmModel<Ort::Float16_t>(builder, spec);
    } else {
      BuildStatefulLstmModel<float>(builder, spec);
    }
  };
}

GetTestModelFn BuildStatefulLstmQDQModel(const StatefulLstmSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    if (spec.kind == StatefulLstmDataKind::QDQU8) {
      BuildStatefulLstmModel<uint8_t>(builder, spec);
    } else {
      BuildStatefulLstmModel<uint16_t>(builder, spec);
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

void AssertStatefulLstmQDQPair(const nlohmann::json& json, const std::string& input,
                               const std::string& prefix, const std::vector<int64_t>& shape, bool u8) {
  const auto& tensors = json.at("graph").at("tensors");
  const float scale = u8 ? 2.0f / 255.0f : 2.0f / 65535.0f;
  const int32_t zp = u8 ? 127 : 32768;
  const auto dtype = u8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16;
  const auto qout = prefix + "_q_out", dqout = prefix + "_dq_out";
  const auto* q = GetStatefulLstmProducer(json, qout);
  const auto* dq = GetStatefulLstmProducer(json, dqout);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(dq, nullptr);
  AssertQnnGraphNode(*q, "Quantize", {input}, {qout});
  AssertQnnGraphNode(*dq, "Dequantize", {qout}, {dqout});
  AssertQnnGraphTensor(tensors.at(input), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(dqout), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(qout), shape, dtype);
  EXPECT_EQ(tensors.at(qout).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(tensors.at(qout).at("quant_params").at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(tensors.at(qout).at("quant_params").at("scale_offset").at("offset"), -zp);
}

void AssertStatefulLstmQDQGraph(const nlohmann::json& json, const StatefulLstmSpec& spec) {
  ASSERT_TRUE(spec.kind == StatefulLstmDataKind::QDQU8 || spec.kind == StatefulLstmDataKind::QDQU16);
  std::array<std::string, 8> inputs = kStatefulLstmInputNames;
  std::array<std::string, 3> outputs = kStatefulLstmOutputNames;
  const bool u8 = spec.kind == StatefulLstmDataKind::QDQU8;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (spec.input_shapes[i].empty()) continue;
    const auto prefix = "qdq_" + inputs[i];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, inputs[i], prefix, spec.input_shapes[i], u8));
    inputs[i] = prefix + "_dq_out";
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (!spec.active_outputs[i]) continue;
    const auto inner = "lstm_" + outputs[i];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, inner, "qdq_" + outputs[i], spec.output_shapes[i], u8));
    outputs[i] = inner;
  }
  // These are the actual inner FLOAT outputs consumed by the output Quantize.
  // Standalone Component/Snapshot output roles remain APP_READ.
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(json, spec, inputs, outputs, false, QNN_TENSOR_TYPE_NATIVE));
}

void AssertStatefulLstmSharedMultiNodeGraph(const nlohmann::json& json) {
  const auto lstms = GetStatefulLstmNodes(json, "Lstm");
  ASSERT_EQ(lstms.size(), 2u);
  EXPECT_TRUE(GetStatefulLstmNodes(json, "Pack").empty());
  const auto& tensors = json.at("graph").at("tensors");
  const auto* shared = GetStatefulLstmProducer(json, "first_Y_h");
  ASSERT_NE(shared, nullptr);
  EXPECT_EQ(shared->at("type"), "Reshape");
  AssertQnnGraphTensor(tensors.at("first_Y_h"), {1, 1, 4}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("first_Y_h").at("type"), QNN_TENSOR_TYPE_APP_READ);
  const nlohmann::json* first = nullptr;
  const nlohmann::json* second = nullptr;
  for (const auto* lstm : lstms) {
    ASSERT_EQ(lstm->at("input_names").size(), 25u);
    ASSERT_EQ(lstm->at("output_names").size(), 3u);
    if (lstm->at("input_names").at(0) == "first_Y_h") second = lstm;
    if (lstm->at("output_names").at(2) == shared->at("input_names").at(0)) first = lstm;
  }
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_NE(first, second);
  EXPECT_EQ(second->at("input_names").at(0), "first_Y_h");
  // Apply the same gate/output/reset oracles to both actual source nodes.
  // Selecting by the real X edge permits the second Lstm in this one partition.
  auto first_spec = kStatefulLstmSpecs[13];
  first_spec.has_reset = false;
  first_spec.input_count = 8;
  first_spec.active_outputs = {false, true, false};
  const std::array<std::string, 8> first_inputs{
      "qdq_first_X_dq_out", "qdq_first_W_dq_out", "qdq_first_R_dq_out", "", "", "", "", ""};
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(json, first_spec, first_inputs,
                                                  {"first_Y", "first_Y_h", "first_Y_c"}, true));
  for (size_t input = 0; input < 3; ++input) {
    const auto name = "first_" + kStatefulLstmInputNames[input];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, name, "qdq_" + name, first_spec.input_shapes[input], true));
  }
  auto second_spec = first_spec;
  second_spec.input_shapes[0] = {1, 1, 4};
  second_spec.input_shapes[1] = {1, 16, 4};
  second_spec.output_shapes[0] = {1, 1, 1, 4};
  const std::array<std::string, 8> second_inputs{
      "first_Y_h", "qdq_second_W_dq_out", "qdq_second_R_dq_out", "", "", "", "", ""};
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(json, second_spec, second_inputs,
                                                  {"second_Y", "second_Y_h", "second_Y_c"}, true));
  for (size_t input = 1; input < 3; ++input) {
    const auto name = "second_" + kStatefulLstmInputNames[input];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, name, "qdq_" + name, second_spec.input_shapes[input], true));
  }
  const auto* second_output = GetStatefulLstmProducer(json, "second_Y_h");
  ASSERT_NE(second_output, nullptr);
  AssertQnnGraphNode(*second_output, "Reshape", {second->at("output_names").at(2).get<std::string>()}, {"second_Y_h"});
  AssertQnnGraphTensor(tensors.at("second_Y_h"), {1, 1, 4}, QNN_DATATYPE_FLOAT_32);
  for (const auto& node : json.at("graph").at("nodes")) {
    if (node.at("type") != "Quantize") continue;
    for (const auto& input : node.at("input_names")) {
      EXPECT_NE(input, "first_Y_h");
      EXPECT_NE(input, "second_Y_h");
      for (const auto* lstm : lstms) {
        for (const auto& output : lstm->at("output_names")) {
          EXPECT_NE(input, output);
        }
      }
    }
  }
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
    // or inference is introduced for the assignment-only cases.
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
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmSessionGraph(temporary.path(), [&](const nlohmann::json& graph) {
    if (multi_node) {
      AssertStatefulLstmSharedMultiNodeGraph(graph);
    } else if (qdq) {
      AssertStatefulLstmQDQGraph(graph, spec);
    } else {
      AssertStatefulLstmGraph(graph, spec);
    }
  }));
}

}  // namespace

class QnnInteg_StatefulLstm_IntegrationTest : public QnnHTPBackendTests {};

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_sanity_forward) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[0]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_sanity_bidirectional) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[1]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_sanity_forward_wo_B) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[2]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_forward_Y_only) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[3]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_bidirectional_Y_h_only) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[4]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_QDQ_u8_sanity_forward) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[5]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_QDQ_u16_sanity_forward) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[6]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_QDQ_u8_bidirectional) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[7]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_QDQ_u16_bidirectional) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[8]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_bidir_6activations_accepted) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[9]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_input_forget_Unsupported) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[10]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_reset_restores_initial_state) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[12]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_Fp16_omitted_reset_retains_state) {
  RunStatefulLstmIntegration(kStatefulLstmSpecs[14]);
}

TEST_F(QnnInteg_StatefulLstm_IntegrationTest, StatefulLSTM_QDQ_u8_NoOutputQ_Shared_MultiNode) {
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
