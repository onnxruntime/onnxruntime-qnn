// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/qdq_node_group_selector.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/stateful_gru_utils.h"
namespace onnxruntime::test {
namespace {
void AssertStatefulGruModelNode(const OrtNodeUnit& unit, const FakeNode& target, const StatefulGruSpec& spec) {
  EXPECT_EQ(&unit.GetNode(), target.AsNode());
  EXPECT_EQ(unit.Name(), "sgru");
  EXPECT_EQ(unit.OpType(), "StatefulGru");
  EXPECT_EQ(unit.Domain(), kQtiAiswDomain);
  EXPECT_EQ(unit.SinceVersion(), 1);
  EXPECT_EQ(unit.Index(), target.id);
  ASSERT_EQ(target.attrs.size(), 3u);
  OrtNodeAttrHelper attrs(unit);
  EXPECT_EQ(attrs.GetString("direction"), std::optional<std::string>(spec.direction));
  EXPECT_EQ(attrs.GetInt64("hidden_size"), std::optional<int64_t>(spec.hidden));
  EXPECT_EQ(attrs.GetInt64("linear_before_reset"), std::optional<int64_t>(spec.linear_before_reset));
  if (spec.kind != StatefulGruDataKind::Fp32) return;

  const auto assert_slots = [](const auto& slots, const auto& values) {
    ASSERT_EQ(slots.size(), values.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      SCOPED_TRACE(i);
      const auto& slot = slots[i];
      const auto* value = values[i];
      EXPECT_EQ(slot.Exists(), value != nullptr);
      EXPECT_FALSE(slot.quant_param.has_value());
      if (value) {
        EXPECT_EQ(slot.name, value->name);
        EXPECT_EQ(slot.type, value->elem_type);
        EXPECT_EQ(slot.shape, std::optional(value->shape));
      }
    }
  };
  ASSERT_NO_FATAL_FAILURE(assert_slots(unit.Inputs(), target.inputs));
  ASSERT_NO_FATAL_FAILURE(assert_slots(unit.Outputs(), target.outputs));
}

void AssertStatefulGruQDQSelection(const OrtNodeUnit& unit, const FakeNode& target, const StatefulGruSpec& spec) {
  ASSERT_EQ(unit.UnitType(), OrtNodeUnit::Type::QDQGroup);
  EXPECT_EQ(unit.GetRedundantClipNode(), nullptr);
  EXPECT_EQ(unit.GetOutputReshapeNode(), nullptr);
  ASSERT_EQ(unit.Inputs().size(), target.inputs.size());
  ASSERT_EQ(unit.Outputs().size(), target.outputs.size());
  ASSERT_EQ(target.outputs.size(), 2u);
  EXPECT_EQ(target.outputs[1] != nullptr, spec.yh);
  EXPECT_EQ(unit.Outputs()[1].Exists(), spec.yh);
  const auto qtype = spec.kind == StatefulGruDataKind::QDQU8 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  std::vector<const OrtNode*> input_dq, output_q;
  for (size_t i = 0; i < target.inputs.size(); ++i) {
    SCOPED_TRACE(i);
    const auto* value = target.inputs[i];
    const auto& input = unit.Inputs()[i];
    if (value == nullptr) {
      EXPECT_FALSE(input.Exists());
    } else if (i == 6) {
      ASSERT_TRUE(spec.reset);
      EXPECT_EQ(value->producer, nullptr);
      EXPECT_EQ(input.name, "sgru_reset");
      EXPECT_EQ(input.type, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
      EXPECT_EQ(input.shape, std::optional<std::vector<int64_t>>(std::in_place));
      EXPECT_FALSE(input.quant_param.has_value());
    } else {
      ASSERT_NE(value->producer, nullptr);
      EXPECT_EQ(value->producer->op_type, "DequantizeLinear");
      input_dq.push_back(value->producer->AsNode());
      EXPECT_EQ(input.name, value->producer->inputs[0]->name);
      EXPECT_EQ(input.type, i == 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : qtype);
      EXPECT_EQ(input.shape, std::optional(value->shape));
      EXPECT_TRUE(input.quant_param.has_value());
    }
  }
  for (size_t i = 0; i < target.outputs.size(); ++i) {
    SCOPED_TRACE(i);
    const auto* value = target.outputs[i];
    const auto& output = unit.Outputs()[i];
    if (value == nullptr) {
      EXPECT_FALSE(output.Exists());
    } else {
      ASSERT_EQ(value->consumers.size(), 1u);
      const auto* quantizer = value->consumers[0];
      EXPECT_EQ(quantizer->op_type, "QuantizeLinear");
      output_q.push_back(quantizer->AsNode());
      EXPECT_EQ(output.name, quantizer->outputs[0]->name);
      EXPECT_EQ(output.type, qtype);
      EXPECT_EQ(output.shape, std::optional(value->shape));
      EXPECT_TRUE(output.quant_param.has_value());
    }
  }
  EXPECT_EQ(input_dq.size(), 3u + static_cast<size_t>(spec.bias) + static_cast<size_t>(spec.initial_h));
  EXPECT_EQ(output_q.size(), static_cast<size_t>(spec.y) + static_cast<size_t>(spec.yh));
  EXPECT_EQ(unit.GetDQNodes(), input_dq);
  EXPECT_EQ(unit.GetQNodes(), output_q);
}

void RunStatefulGruSnapshot(const StatefulGruSpec& spec) {
  const QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  ModelTestBuilder model;
  BuildStatefulGruModel(spec)(model);
  CompleteStatefulGruModel(model, 21);
  auto graph = StatefulGruModelGraph(model);
  ASSERT_NE(graph.target, nullptr);

  OpBuilderTestContext ctx;
  ctx.qnn_interface = htp.qnn_interface;
  ctx.backend_handle = htp.backend_handle;
  StatefulGruModelGraph::InstallStatefulGruGraphStubs(ctx.stub_ort_api);
  OrtGlobalApiOverride api(&ctx.stub_ort_api);
  qnn::utils::UniqueNameGenerator().Reset();
  auto wrapper = MakeStatefulGruWrapper(ctx, graph.graph);
  ctx.graph_emitter = ctx.backend_manager.Get()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, htp.context_handle, "test_graph", nullptr));

  const auto [units, node_to_unit] = GetAllOrtNodeUnits(ctx.stub_ort_api, graph.graph.AsGraph(), ctx.ort_logger);
  ASSERT_EQ(node_to_unit.size(), graph.graph.nodes.size());
  const auto& unit = *node_to_unit.at(graph.target->AsNode());
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruModelNode(unit, *graph.target, spec));
  if (spec.kind == StatefulGruDataKind::Fp32) {
    EXPECT_EQ(unit.UnitType(), OrtNodeUnit::Type::SingleNode);
  } else {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruQDQSelection(unit, *graph.target, spec));
  }

  // Use the real QNN order for the selected GRU and the residual boundary Q/DQ.
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups;
  auto status = qnn::GetQnnNodeGroups(groups, *wrapper, node_to_unit, units.size(), ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  for (const auto& group : groups) {
    SCOPED_TRACE(group->GetTargetNodeUnit()->Name());
    status = group->IsSupported(*wrapper, ctx.ort_logger);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    status = group->AddToModelBuilder(*wrapper, ctx.ort_logger);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  if (spec.kind == StatefulGruDataKind::Fp32) {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruGraph(wrapper->GetQnnJSONGraph(), spec));
  } else {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruQDQGraph(wrapper->GetQnnJSONGraph(), spec));
  }
  if (!spec.reset) {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruDefaultResetBuffer(*wrapper, spec));
  }
  AssertSnapshotJson(*wrapper, spec.name);
}
}  // namespace
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_sanity_forward) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[0]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_sanity_forward_wo_B) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[1]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_forward_Y_only) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[2]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_bidirectional) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[8]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_bidirectional_Y_h_only) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[9]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_with_reset) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[12]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_reset_restores_initial_state) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[13]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_matches_standard_gru_across_inferences) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[14]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_omitted_reset_retains_state) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[15]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_QDQ_u8_fallback_forward_lbr0) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[3]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_QDQ_u8_fallback_forward_lbr0_with_reset) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[4]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_QDQ_u8_native_forward_lbr1) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[5]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_QDQ_u16_sanity_forward) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[6]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_QDQ_u8_missing_Y_h_fallback) { RunStatefulGruSnapshot(kStatefulGruParitySpecs[7]); }
}  // namespace onnxruntime::test
#endif
