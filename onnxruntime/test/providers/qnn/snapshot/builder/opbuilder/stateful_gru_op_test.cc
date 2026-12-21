// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <stdexcept>
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/statefulgru_utils.h"
namespace onnxruntime::test {
namespace {
// Read real tensor metadata before the mock holder overrides the global ORT API.
void MakeStatefulGruModelInputs(const ModelTestBuilder& model, std::vector<OrtNodeUnitIODef>& inputs) {
  const auto& graph = model.model_.graph();
  ASSERT_EQ(graph.node_size(), 1);
  size_t present = 0;
  for (const auto& name : graph.node(0).input()) {
    if (name.empty()) {
      inputs.push_back(MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
      continue;
    }
    ++present;
    const auto feed = model.feeds_.find(name);
    ASSERT_NE(feed, model.feeds_.end()) << name;
    const auto info = feed->second.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    const auto value = std::find_if(graph.input().begin(), graph.input().end(),
                                    [&](const auto& item) { return item.name() == name; });
    ASSERT_NE(value, graph.input().end()) << name;
    const auto& tensor = value->type().tensor_type();
    EXPECT_EQ(tensor.elem_type(), info.GetElementType());
    ASSERT_EQ(static_cast<size_t>(tensor.shape().dim_size()), shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      ASSERT_TRUE(tensor.shape().dim(static_cast<int>(i)).has_dim_value());
      EXPECT_EQ(tensor.shape().dim(static_cast<int>(i)).dim_value(), shape[i]);
    }
    inputs.push_back(MakeMockIODef(name, info.GetElementType(), shape));
  }
  EXPECT_EQ(present, model.feeds_.size());
  EXPECT_EQ(present, static_cast<size_t>(graph.input_size()));
}
void MakeStatefulGruModelOutputs(const ModelTestBuilder& model, std::vector<OrtNodeUnitIODef>& outputs) {
  const auto& graph = model.model_.graph();
  ASSERT_EQ(graph.node_size(), 1);
  size_t present = 0;
  for (const auto& name : graph.node(0).output()) {
    if (name.empty()) {
      outputs.push_back(MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
      continue;
    }
    ++present;
    const auto value = std::find_if(graph.output().begin(), graph.output().end(),
                                    [&](const auto& item) { return item.name() == name; });
    ASSERT_NE(value, graph.output().end()) << name;
    const auto& tensor = value->type().tensor_type();
    std::vector<int64_t> shape;
    for (const auto& dim : tensor.shape().dim()) {
      ASSERT_TRUE(dim.has_dim_value());
      shape.push_back(dim.dim_value());
    }
    outputs.push_back(MakeMockIODef(name, static_cast<ONNXTensorElementDataType>(tensor.elem_type()), shape));
  }
  EXPECT_EQ(present, static_cast<size_t>(graph.output_size()));
}
MockNodeUnit BuildStatefulGruModelNode(const ModelTestBuilder& model,
                                       const std::vector<OrtNodeUnitIODef>& inputs,
                                       const std::vector<OrtNodeUnitIODef>& outputs) {
  const auto& source = model.model_.graph().node(0);
  std::vector<FakeOpAttr> attributes;
  for (const auto& attr : source.attribute()) {
    if (attr.type() == ONNX_NAMESPACE::AttributeProto_AttributeType_STRING)
      attributes.push_back(FakeOpAttr::MakeString(attr.name(), attr.s()));
    else {
      if (attr.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INT) {
        throw std::runtime_error("StatefulGru model attribute must be STRING or INT");
      }
      attributes.push_back(FakeOpAttr::MakeInt64(attr.name(), attr.i()));
    }
  }
  const auto& imports = model.model_.opset_import();
  const auto imported = std::find_if(imports.begin(), imports.end(),
                                     [&](const auto& item) { return item.domain() == source.domain(); });
  if (imported == imports.end()) {
    throw std::runtime_error("StatefulGru model is missing its domain import");
  }
  return MakeMockNodeUnit(source.op_type(), inputs, outputs, source.name(), source.domain(),
                          static_cast<int>(imported->version()), 0, std::move(attributes));
}
void AssertStatefulGruModelNode(const ModelTestBuilder& model, const MockNodeUnit& holder,
                                const std::vector<OrtNodeUnitIODef>& inputs,
                                const std::vector<OrtNodeUnitIODef>& outputs) {
  const auto& source = model.model_.graph().node(0);
  const auto& node = holder.Get();
  EXPECT_EQ(node.Name(), source.name());
  EXPECT_EQ(node.OpType(), source.op_type());
  EXPECT_EQ(node.Domain(), source.domain());
  EXPECT_EQ(node.SinceVersion(), 1);
  EXPECT_EQ(node.Index(), 0u);
  ASSERT_EQ(node.Inputs().size(), inputs.size());
  ASSERT_EQ(node.Outputs().size(), outputs.size());
  for (const auto& pair : {std::make_pair(&node.Inputs(), &inputs), std::make_pair(&node.Outputs(), &outputs)}) {
    for (size_t i = 0; i < pair.first->size(); ++i) {
      const auto& actual = pair.first->at(i);
      const auto& expected = pair.second->at(i);
      EXPECT_EQ(actual.name, expected.name);
      EXPECT_EQ(actual.Exists(), expected.Exists());
      EXPECT_EQ(actual.type, expected.type);
      EXPECT_EQ(actual.shape, expected.shape);
      EXPECT_FALSE(actual.quant_param.has_value());
    }
  }
  ASSERT_EQ(source.attribute_size(), 3);
  OrtNodeAttrHelper attributes(node);
  for (const auto& attr : source.attribute()) {
    EXPECT_TRUE(attributes.HasAttr(attr.name()));
    if (attr.name() == "direction") {
      ASSERT_EQ(attr.type(), ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
      EXPECT_EQ(attributes.GetString(attr.name()), std::optional<std::string>(attr.s()));
    } else {
      EXPECT_TRUE(attr.name() == "hidden_size" || attr.name() == "linear_before_reset");
      ASSERT_EQ(attr.type(), ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
      EXPECT_EQ(attributes.GetInt64(attr.name()), std::optional<int64_t>(attr.i()));
    }
  }
}
void RunStatefulGruFp32Snapshot(const StatefulGruSpec& s) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  ModelTestBuilder model;
  BuildStatefulGruFp32Model(s)(model);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", 21}, {kMSDomain, 1}, {"qti_aisw", 1}}) {
    auto* imported = model.model_.add_opset_import();
    imported->set_domain(domain);
    imported->set_version(version);
  }
  model.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::vector<OrtNodeUnitIODef> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(MakeStatefulGruModelInputs(model, inputs));
  ASSERT_NO_FATAL_FAILURE(MakeStatefulGruModelOutputs(model, outputs));
  std::vector<std::string> names, output_names;
  for (const auto& input : inputs)
    if (input.Exists()) names.push_back(input.name);
  for (const auto& output : outputs)
    if (output.Exists()) output_names.push_back(output.name);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, names, output_names);
  ASSERT_NE(wrapper, nullptr);
  auto node = BuildStatefulGruModelNode(model, inputs, outputs);
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruModelNode(model, node, inputs, outputs));
  const auto* builder = qnn::GetOpBuilder("StatefulGru");
  ASSERT_NE(builder, nullptr);
  auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruGraph(wrapper->GetQnnJSONGraph(), s));
  if (!s.reset) {
    ASSERT_NO_FATAL_FAILURE(AssertStatefulGruDefaultResetBuffer(*wrapper, s));
  }
  AssertSnapshotJson(*wrapper, s.name);
}
}  // namespace
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_sanity_forward) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[0]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_sanity_forward_wo_B) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[1]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_forward_Y_only) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[2]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_bidirectional) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[8]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_bidirectional_Y_h_only) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[9]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_with_reset) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[12]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_reset_restores_initial_state) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[13]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_matches_standard_gru_across_inferences) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[14]); }
TEST(QnnSnapshot_StatefulGru_OpBuilderTest, StatefulGRU_Fp32_omitted_reset_retains_state) { RunStatefulGruFp32Snapshot(kStatefulGruParitySpecs[15]); }
}  // namespace onnxruntime::test
#endif
