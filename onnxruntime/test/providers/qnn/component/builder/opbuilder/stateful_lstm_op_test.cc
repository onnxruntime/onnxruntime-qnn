// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "gtest/gtest.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_lstm/stateful_lstm_utils.h"

namespace onnxruntime::test {
namespace {

thread_local decltype(OrtApi::ReadOpAttr) g_stateful_lstm_read_attribute = nullptr;
int g_stateful_lstm_validation_calls = 0;

// FLOAT and STRINGS payloads are local to this operator's mock construction.
// The production shared LSTM builder does not read activations; the source
// attribute still carries the same six lowercase values as the legacy model.
void InstallStatefulLstmAttributeStubs(OrtApi& api) {
  g_stateful_lstm_read_attribute = api.ReadOpAttr;
  api.ReadOpAttr = [](const OrtOpAttr* attribute, OrtOpAttrType type, void* buffer,
                      size_t size, size_t* required) noexcept -> OrtStatus* {
    const auto* attr = reinterpret_cast<const FakeOpAttr*>(attribute);
    if (attr->type == type && type == OrtOpAttrType::ORT_OP_ATTR_FLOAT) {
      *required = sizeof(float);
      if (buffer != nullptr && size >= *required) std::memcpy(buffer, &attr->int64_value, sizeof(float));
      return nullptr;
    }
    if (attr->type == type && type == OrtOpAttrType::ORT_OP_ATTR_STRINGS) {
      *required = attr->string_value.size();
      if (buffer != nullptr && size >= *required) std::memcpy(buffer, attr->string_value.data(), *required);
      return nullptr;
    }
    return g_stateful_lstm_read_attribute(attribute, type, buffer, size, required);
  };
}

MockNodeUnit MakeStatefulLstmNode(const StatefulLstmSpec& spec) {
  g_mock_init_reg.clear();
  const auto dtype = spec.kind == StatefulLstmDataKind::Fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  std::vector<OrtNodeUnitIODef> inputs, outputs;
  for (size_t i = 0; i < std::min(spec.input_count, size_t{8}); ++i) {
    inputs.push_back(spec.input_shapes[i].empty()
                         ? MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED)
                         : MakeMockIODef(kStatefulLstmInputNames[i], dtype, spec.input_shapes[i]));
  }
  if (spec.has_reset) inputs.push_back(MakeMockIODef("slstm_reset", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, std::vector<int64_t>{}));
  for (size_t i = 0; i < 3; ++i) {
    outputs.push_back(spec.active_outputs[i] ? MakeMockIODef(kStatefulLstmOutputNames[i], dtype, spec.output_shapes[i])
                                             : MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
  }
  if (spec.input_forget != 0) outputs.resize(1);
  std::vector<FakeOpAttr> attrs{FakeOpAttr::MakeString("direction", spec.direction),
                                FakeOpAttr::MakeInt64("hidden_size", 4)};
  if (spec.input_forget != 0) attrs.push_back(FakeOpAttr::MakeInt64("input_forget", spec.input_forget));
  if (spec.six_activations) {
    FakeOpAttr attr;
    attr.name = "activations";
    attr.type = OrtOpAttrType::ORT_OP_ATTR_STRINGS;
    for (const auto& activation : kStatefulLstmActivations) {
      attr.string_value += activation;
      attr.string_value.push_back('\0');
    }
    attrs.push_back(std::move(attr));
  }
  if (spec.clip != 0.0f) {
    FakeOpAttr attr;
    attr.name = "clip";
    attr.type = OrtOpAttrType::ORT_OP_ATTR_FLOAT;
    std::memcpy(&attr.int64_value, &spec.clip, sizeof(spec.clip));
    attrs.push_back(std::move(attr));
  }
  // QDQ source cases have an actual SingleNode FLOAT inner StatefulLstm builder.
  // Do not manufacture a native StatefulLstm QDQGroup.
  return MakeMockNodeUnit("StatefulLstm", std::move(inputs), std::move(outputs), spec.node_name,
                          "qti_aisw", 1, 0, std::move(attrs));
}

void RunStatefulLstmComponent(const StatefulLstmSpec& spec, const char* rejection = nullptr) {
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  g_stateful_lstm_validation_calls = 0;
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ++g_stateful_lstm_validation_calls;
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_TENSOR_NO_ERROR;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_GRAPH_NO_ERROR;
  };
  for (size_t i = 0; i < 8; ++i) {
    if (!spec.input_shapes[i].empty()) {
      ctx.input_info.indices[kStatefulLstmInputNames[i]] = ctx.input_info.names.size();
      ctx.input_info.names.push_back(kStatefulLstmInputNames[i]);
    }
  }
  if (spec.has_reset) {
    ctx.input_info.indices["slstm_reset"] = ctx.input_info.names.size();
    ctx.input_info.names.push_back("slstm_reset");
  }
  for (size_t i = 0; i < 3; ++i) {
    if (spec.active_outputs[i]) {
      ctx.output_info.indices[kStatefulLstmOutputNames[i]] = ctx.output_info.names.size();
      ctx.output_info.names.push_back(kStatefulLstmOutputNames[i]);
    }
  }
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto node = MakeStatefulLstmNode(spec);
  EXPECT_EQ(node.Get().UnitType(), OrtNodeUnit::Type::SingleNode);
  OrtApi attribute_api = Ort::GetApi();
  InstallStatefulLstmAttributeStubs(attribute_api);
  OrtGlobalApiOverride attribute_override(&attribute_api);
  const auto* builder = qnn::GetOpBuilder("StatefulLstm");
  ASSERT_NE(builder, nullptr);
  if (rejection != nullptr) {
    const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find(rejection), std::string::npos) << status.GetErrorMessage();
    EXPECT_EQ(g_stateful_lstm_validation_calls, 0);
    EXPECT_TRUE(GetStatefulLstmNodes(wrapper->GetQnnJSONGraph(), "Lstm").empty());
    return;
  }
  int context_token{};
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "stateful_lstm"));
  ASSERT_TRUE(builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false).IsOK());
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(wrapper->GetQnnJSONGraph(), spec));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmStaticZeros(*wrapper));
}

}  // namespace

class QnnUnit_StatefulLstm_ComponentTest : public ::testing::Test {};

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_sanity_forward) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[0]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_sanity_bidirectional) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[1]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_sanity_forward_wo_B) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[2]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_forward_Y_only) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[3]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_bidirectional_Y_h_only) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[4]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_QDQ_u8_sanity_forward) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[5]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_QDQ_u16_sanity_forward) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[6]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_QDQ_u8_bidirectional) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[7]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_QDQ_u16_bidirectional) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[8]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_bidir_6activations_accepted) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[9]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_input_forget_Unsupported) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[10], "input_forget=1 for StatefulLstm");
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_with_reset) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[11]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_reset_restores_initial_state) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[12]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_Fp16_omitted_reset_retains_state) {
  RunStatefulLstmComponent(kStatefulLstmSpecs[14]);
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_InvalidDirection_Unsupported) {
  auto spec = kStatefulLstmSpecs[13];
  spec.has_reset = false;
  spec.input_count = 8;
  spec.direction = "sideways";
  RunStatefulLstmComponent(spec, "direction must be one of");
}

TEST_F(QnnUnit_StatefulLstm_ComponentTest, StatefulLSTM_NonzeroClip_Unsupported) {
  auto spec = kStatefulLstmSpecs[13];
  spec.has_reset = false;
  spec.input_count = 8;
  spec.clip = 1.0f;
  RunStatefulLstmComponent(spec, "gate-input activation clamp");
}

}  // namespace onnxruntime::test

#endif
