// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/statefulgru_utils.h"
namespace onnxruntime::test {
namespace {
inline std::vector<OrtNodeUnitIODef> MakeStatefulGruInputs(const StatefulGruSpec& s) {
  std::vector<OrtNodeUnitIODef> inputs;
  for (const char* name : {"X", "W", "R"}) inputs.push_back(MakeMockIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, MakeStatefulGruInput(s, name).GetShape()));
  inputs.push_back(s.bias ? MakeMockIODef("B", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, MakeStatefulGruInput(s, "B").GetShape()) : MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
  inputs.push_back(MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
  inputs.push_back(s.initial_h ? MakeMockIODef("initial_h", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, MakeStatefulGruInput(s, "initial_h").GetShape()) : MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
  if (s.reset) inputs.push_back(MakeMockIODef("sgru_reset", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, std::vector<int64_t>{}));
  return inputs;
}
inline std::vector<OrtNodeUnitIODef> MakeStatefulGruOutputs(const StatefulGruSpec& s) {
  const int64_t dirs = std::string(s.direction) == "bidirectional" ? 2 : 1;
  return {
      s.y ? MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{s.sequence, dirs, s.batch, s.hidden}) : MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED),
      s.yh ? MakeMockIODef("Y_h", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{dirs, s.batch, s.hidden}) : MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED)};
}
inline MockNodeUnit BuildStatefulGruMockModel(const StatefulGruSpec& s,
                                              std::vector<OrtNodeUnitIODef> inputs,
                                              std::vector<OrtNodeUnitIODef> outputs) {
  return MakeMockNodeUnit("StatefulGru", std::move(inputs), std::move(outputs), "sgru", "qti_aisw", 1, 0,
                          {FakeOpAttr::MakeString("direction", s.direction), FakeOpAttr::MakeInt64("hidden_size", s.hidden), FakeOpAttr::MakeInt64("linear_before_reset", s.linear_before_reset)});
}
// Use the maintained Component private-member access convention. Inspect the
// stored node list itself: backend callbacks alone miss nodes queued before Compose.
struct StatefulGruNodePropertiesTag {
  using type = std::vector<qnn::QnnOpProperty> qnn::QnnModelWrapper::*;
  friend type GetStatefulGruNodeProperties(StatefulGruNodePropertiesTag);
};
template <typename Tag, typename Tag::type Member>
struct StatefulGruPrivateMember {
  friend typename Tag::type GetStatefulGruNodeProperties(Tag) { return Member; }
};
template struct StatefulGruPrivateMember<StatefulGruNodePropertiesTag, &qnn::QnnModelWrapper::qnn_op_property_list_>;
void AssertStatefulGruNoNodeEmission(const qnn::QnnModelWrapper& wrapper) {
  EXPECT_TRUE((wrapper.*GetStatefulGruNodeProperties(StatefulGruNodePropertiesTag{})).empty());
}
void RunStatefulGruRejection(bool extra_input, bool extra_output,
                             ONNXTensorElementDataType reset_type, const std::vector<int64_t>& reset_shape,
                             const char* diagnostic, bool translate) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  size_t validation_calls = 0;
  ctx.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&validation_calls);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle, Qnn_OpConfig_t) {
    ++*reinterpret_cast<size_t*>(handle);
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  const int64_t sequence = extra_input || extra_output ? 4 : 5;
  const int64_t hidden = extra_input || extra_output ? 2 : 4;
  std::vector<OrtNodeUnitIODef> inputs{
      MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{sequence, 1, 3}),
      MakeMockIODef("W", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 3 * hidden, 3}),
      MakeMockIODef("R", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 3 * hidden, hidden})};
  if (extra_input || reset_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
    for (size_t i = 3; i < 6; ++i) inputs.push_back(MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
    inputs.push_back(reset_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED ? MakeMockIODef("", reset_type) : MakeMockIODef("sgru_reset", reset_type, reset_shape));
  }
  if (extra_input) inputs.push_back(MakeMockIODef("unexpected_input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1}));
  std::vector<OrtNodeUnitIODef> outputs{
      MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{sequence, 1, 1, hidden}),
      MakeMockIODef("Y_h", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1, hidden})};
  if (extra_output) outputs.push_back(MakeMockIODef("unexpected_output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 1, 2}));
  auto node = MakeMockNodeUnit("StatefulGru", inputs, outputs, "sgru", "qti_aisw", 1, 0,
                               {FakeOpAttr::MakeString("direction", "forward"), FakeOpAttr::MakeInt64("hidden_size", hidden), FakeOpAttr::MakeInt64("linear_before_reset", 0)});
  const auto* builder = qnn::GetOpBuilder("StatefulGru");
  ASSERT_NE(builder, nullptr);
  const auto status = translate ? builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false) : builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find(diagnostic), std::string::npos) << status.GetErrorMessage();
  AssertStatefulGruNoNodeEmission(*wrapper);
  EXPECT_EQ(validation_calls, 0u);
}
void RunStatefulGruDefaultResetComponent(const StatefulGruSpec& s) {
  ASSERT_FALSE(s.reset);
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto inputs = MakeStatefulGruInputs(s);
  auto outputs = MakeStatefulGruOutputs(s);
  for (const auto& input : inputs) {
    if (!input.Exists()) continue;
    ctx.input_info.indices.emplace(input.name, ctx.input_info.names.size());
    ctx.input_info.names.push_back(input.name);
  }
  for (const auto& output : outputs) {
    if (!output.Exists()) continue;
    ctx.output_info.indices.emplace(output.name, ctx.output_info.names.size());
    ctx.output_info.names.push_back(output.name);
  }
  int context_token{};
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
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token),
                                      "stateful_gru"));
  auto node = BuildStatefulGruMockModel(s, std::move(inputs), std::move(outputs));
  const auto* builder = qnn::GetOpBuilder("StatefulGru");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruDefaultResetBuffer(*wrapper, s));
}
}  // namespace
TEST(QnnUnit_StatefulGru_ComponentTest, StatefulGRU_extra_input_Unsupported) {
  for (bool translate : {false, true}) RunStatefulGruRejection(true, false, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {}, "StatefulGru should receive inputs ranging from 3 to 7!", translate);
}
TEST(QnnUnit_StatefulGru_ComponentTest, StatefulGRU_extra_output_Unsupported) {
  for (bool translate : {false, true}) RunStatefulGruRejection(false, true, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {}, "StatefulGru should produce at most 2 outputs!", translate);
}
TEST(QnnUnit_StatefulGru_ComponentTest, ResetWrongDtypeRejectsBeforeEmission) {
  RunStatefulGruRejection(false, false, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}, "StatefulGru reset input must have QNN BOOL_8 data type", false);
}
TEST(QnnUnit_StatefulGru_ComponentTest, ResetNonScalarShapeRejectsBeforeEmission) {
  RunStatefulGruRejection(false, false, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, {2}, "StatefulGru reset input must be a scalar", false);
}
TEST(QnnUnit_StatefulGru_ComponentTest, DefaultResetFalseBufferConnectedToGruInput14) {
  for (size_t index : {0u, 1u, 2u, 8u, 9u, 15u}) {
    SCOPED_TRACE(kStatefulGruParitySpecs[index].name);
    ASSERT_NO_FATAL_FAILURE(RunStatefulGruDefaultResetComponent(kStatefulGruParitySpecs[index]));
  }
}
}  // namespace onnxruntime::test
#endif
