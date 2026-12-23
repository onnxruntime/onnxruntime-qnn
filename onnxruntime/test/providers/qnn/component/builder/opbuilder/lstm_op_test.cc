// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lstm/lstm_utils.h"

namespace onnxruntime::test {
namespace {

class QnnUnit_LSTM_OpBuilderTest : public ::testing::Test {};

// Only graph emission is stubbed. Production input adaptation and synthesized
// buffers remain real; these tests make no QNN CPU device/runtime claim.
void RunLSTMComponent(const LSTMSpec& spec) {
  ModelTestBuilder model;
  BuildLSTMFp32Model(spec)(model);
  qnn::utils::UniqueNameGenerator().Reset();
  OpBuilderTestContext ctx;
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                     const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = context;
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  auto node = MakeLSTMNode(model, spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = MakeLSTMInputNames(spec);
  for (size_t i = 0; i < ctx.input_info.names.size(); ++i) {
    ctx.input_info.indices[ctx.input_info.names[i]] = i;
  }
  ctx.output_info.names = MakeLSTMOutputNames(spec);
  for (size_t i = 0; i < ctx.output_info.names.size(); ++i) {
    ctx.output_info.indices[ctx.output_info.names[i]] = i;
  }
  qnn::ModelSettings settings{};
  settings.enable_htp_monolithic_lstm = spec.monolithic;
  auto wrapper = ctx.CreateWrapper(settings);
  ASSERT_NE(wrapper, nullptr);
  ctx.graph_emitter = ctx.backend_manager.Get()->CreateGraphEmitter();
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter,
                                      reinterpret_cast<Qnn_ContextHandle_t>(&ctx.fake_graph_sentinel_), "lstm_component"));
  const auto* builder = qnn::GetOpBuilder("LSTM");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const auto& tensors = wrapper->GetModelTensorsMap();
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    if (!spec.inputs[i].present) continue;
    const auto found = tensors.find(kLSTMInputNames[i]);
    ASSERT_NE(found, tensors.end()) << kLSTMInputNames[i];
    EXPECT_EQ(found->second.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    const auto& dims = found->second.GetTensorDims();
    EXPECT_EQ(std::vector<int64_t>(dims.begin(), dims.end()), spec.inputs[i].shape);
    EXPECT_EQ(found->second.GetTensorType(), spec.inputs[i].initializer ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(qnn::GetQnnTensorQParams(found->second.GetQnnTensor()).encodingDefinition, QNN_DEFINITION_UNDEFINED);
  }
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    const auto found = tensors.find(kLSTMOutputNames[i]);
    if (!spec.outputs[i]) {
      EXPECT_EQ(found, tensors.end());
      continue;
    }
    ASSERT_NE(found, tensors.end());
    const auto& dims = found->second.GetTensorDims();
    EXPECT_EQ(std::vector<int64_t>(dims.begin(), dims.end()), MakeLSTMOutputShape(spec, i));
    EXPECT_EQ(found->second.GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(found->second.GetTensorType(), QNN_TENSOR_TYPE_APP_READ);
    EXPECT_EQ(qnn::GetQnnTensorQParams(found->second.GetQnnTensor()).encodingDefinition, QNN_DEFINITION_UNDEFINED);
  }
  ASSERT_NO_FATAL_FAILURE(AssertLSTMInitializerBuffers(*wrapper, model));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  // Shared zero-content owner for corresponding FLOAT32 QDQ LSTM cases. The
  // constructors run before the unrolled/monolithic production branch.
  ASSERT_NO_FATAL_FAILURE(AssertLSTMDefaultBuffers(*wrapper, wrapper->GetQnnJSONGraph(), spec));
}

void AssertLSTMRejected(const LSTMSpec& spec, std::vector<FakeOpAttr> attributes,
                        const char* diagnostic) {
  ModelTestBuilder model;
  BuildLSTMFp32Model(spec)(model);
  OpBuilderTestContext ctx;
  auto node = MakeLSTMNode(model, spec, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::move(attributes));
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("LSTM");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find(diagnostic), std::string::npos);
  EXPECT_TRUE(wrapper->GetModelTensorsMap().empty());
  EXPECT_FALSE(wrapper->ComposeQnnGraph(true));
}

}  // namespace

TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_forward) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_forward")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_reverse) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_reverse")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_B) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_B");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_H) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_H");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_C) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_C");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_HC) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_HC");
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
  spec.monolithic = true;
  ASSERT_NO_FATAL_FAILURE(RunLSTMComponent(spec));
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_wo_P) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_wo_P")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_all_initializer) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_all_initializer")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_Y_only) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_Y_only")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_Y_h_only) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_Y_h_only")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_sanity_bidirectional_Y_c_only) { RunLSTMComponent(GetLSTMSpec("LSTM_FP32_sanity_bidirectional_Y_c_only")); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, LSTM_FP32_layout1_forward) { AssertLSTMRejected(GetLSTMSpec("LSTM_FP32_layout1_forward"), {}, "Unsupported layout mode1"); }
TEST_F(QnnUnit_LSTM_OpBuilderTest, RejectNonDefaultActivations) {
  AssertLSTMRejected(GetLSTMSpec("LSTM_FP32_sanity_forward"),
                     {FakeOpAttr::MakeStrings("activations", {"Relu", "Tanh", "Tanh"})}, "non-default activations");
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, RejectNonzeroClip) {
  AssertLSTMRejected(GetLSTMSpec("LSTM_FP32_sanity_forward"), {FakeOpAttr::MakeFloat("clip", 0.5f)}, "gate-input activation clamp");
}
TEST_F(QnnUnit_LSTM_OpBuilderTest, RejectInvalidDirection) {
  auto spec = GetLSTMSpec("LSTM_FP32_sanity_forward");
  spec.direction = "invalid";
  AssertLSTMRejected(spec, {}, "direction must be one of");
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
