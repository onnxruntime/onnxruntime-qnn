// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component tests for the shared inference and contract infrastructure. Synthetic capacity facts do
// not imply production NonZero support.

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

#include "core/providers/qnn/builder/shape_inference/qnn_shape_contract.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

using namespace qnn::shape;

namespace {

constexpr int32_t kFloat = 1;

TensorFact Decl(int32_t dtype, const std::vector<int64_t>& dims, const std::vector<std::string>& symbols = {}) {
  TensorFact fact;
  fact.dtype = dtype;
  fact.rank_known = true;
  for (size_t i = 0; i < dims.size(); ++i) {
    const std::string symbol = i < symbols.size() ? symbols[i] : "";
    fact.dims.push_back(dims[i] >= 0 ? Dim::Exact(dims[i]) : (symbol.empty() ? Dim::Unknown() : Dim::Symbolic(symbol)));
    fact.dims.back().symbol = symbol;
  }
  return fact;
}

TensorFact UnknownDecl(int32_t dtype) {
  TensorFact fact;
  fact.dtype = dtype;
  return fact;
}

InferenceNode Node(const std::string& name, const std::string& op, std::vector<std::string> inputs,
                   std::vector<std::string> outputs, int since_version = 13, const std::string& domain = "") {
  InferenceNode node;
  node.name = name;
  node.op_type = op;
  node.domain = domain;
  node.since_version = since_version;
  node.inputs = std::move(inputs);
  node.outputs = std::move(outputs);
  return node;
}

InferenceInitializer IntInit(const std::string& name, std::vector<int64_t> values, bool immutable = true) {
  InferenceInitializer init;
  init.name = name;
  init.fact = Decl(kDtypeInt64, {static_cast<int64_t>(values.size())});
  init.immutable = immutable;
  init.int64_data = std::move(values);
  return init;
}

// X [N,3,4] -> Transpose(0,2,1) -> T -> Reshape(T, [0,-1]) -> R -> Identity -> Y
InferenceGraph StaticChainGraph(int64_t batch = -1) {
  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.output_names = {"Y"};
  g.declared["X"] = Decl(kFloat, {batch, 3, 4}, {"N", "", ""});
  g.initializers.push_back(IntInit("shape", {0, -1}));
  for (const char* name : {"T", "R", "Y"}) {
    g.declared[name] = UnknownDecl(kFloat);
  }
  InferenceNode transpose = Node("tr", "Transpose", {"X"}, {"T"});
  transpose.attributes["perm"].ints = std::vector<int64_t>{0, 2, 1};
  g.nodes.push_back(transpose);
  g.nodes.push_back(Node("rs", "Reshape", {"T", "shape"}, {"R"}, 14));
  g.nodes.push_back(Node("id", "Identity", {"R"}, {"Y"}));
  return g;
}

}  // namespace

TEST(QnnUnit_ShapeInferenceTest, CheckedArithmeticRejectsOverflow) {
  EXPECT_EQ(CheckedMul(6, 7), 42);
  EXPECT_EQ(CheckedMul(0, std::numeric_limits<int64_t>::max()), 0);
  EXPECT_FALSE(CheckedMul(std::numeric_limits<int64_t>::max(), 2).has_value());
  EXPECT_FALSE(CheckedMul(-1, 2).has_value());
}

TEST(QnnUnit_ShapeInferenceTest, MergeCapacityRequiresSameFixedExtent) {
  TensorFact existing = Decl(kDtypeInt64, {-1});
  existing.dims[0] = Dim::Capacity(6);
  TensorFact incoming = existing;
  incoming.dims[0] = Dim::Exact(6);
  std::string reason;
  ASSERT_TRUE(MergeFacts(existing, incoming, reason)) << reason;
  EXPECT_EQ(existing.dims[0], Dim::Capacity(6));

  incoming.dims[0] = Dim::Capacity(4);
  EXPECT_FALSE(MergeFacts(existing, incoming, reason));
  EXPECT_NE(reason.find("dimension P=6 contradicts P=4"), std::string::npos);
  EXPECT_EQ(existing.dims[0], Dim::Capacity(6));

  existing.compile_values = std::vector<int64_t>{6};
  incoming = existing;
  incoming.compile_values = std::vector<int64_t>{4};
  EXPECT_FALSE(MergeFacts(existing, incoming, reason));
  EXPECT_NE(reason.find("compile-known shape/control values contradict"), std::string::npos);
}

TEST(QnnUnit_ShapeInferenceTest, SubgraphPresenceIsRecordedWithoutCopyingBodies) {
  StubApiEnv env;
  InstallFakeGraphApiStubs(env.stub_ort_api);
  env.stub_ort_api.Node_GetNumSubgraphs = [](const OrtNode*, size_t* count) noexcept -> OrtStatus* {
    *count = 1;
    return nullptr;
  };
  env.stub_ort_api.Node_GetSubgraphs = [](const OrtNode*, const OrtGraph**, size_t,
                                          const char**) noexcept -> OrtStatus* {
    ADD_FAILURE() << "Nested graph bodies must not be copied";
    return nullptr;
  };
  FakeGraph graph;
  graph.nodes = {{"", "Loop", "", 13}, {"", "Loop", "", 13}};
  OrtGlobalApiOverride api_override(&env.stub_ort_api);
  InferenceGraph inferred;
  ASSERT_TRUE(qnn::BuildShapeInferenceGraph(env.stub_ort_api, *graph.AsGraph(), "main", inferred).IsOK());
  ASSERT_EQ(inferred.nodes.size(), 2u);
  EXPECT_TRUE(inferred.nodes[0].has_subgraphs);
  EXPECT_TRUE(inferred.nodes[1].has_subgraphs);
  env.stub_ort_api.Node_GetNumSubgraphs = [](const OrtNode*, size_t* count) noexcept -> OrtStatus* {
    *count = 0;
    return nullptr;
  };
  ASSERT_TRUE(qnn::BuildShapeInferenceGraph(env.stub_ort_api, *graph.AsGraph(), "main", inferred).IsOK());
  ASSERT_EQ(inferred.nodes.size(), 2u);
  EXPECT_FALSE(inferred.nodes[0].has_subgraphs);
  EXPECT_FALSE(inferred.nodes[1].has_subgraphs);
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherInfersOrdinaryOpWithoutLocalFormula) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  ASSERT_EQ(registry.Find("", "MatMul", 13), nullptr);
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X", "W"};
  graph.output_names = {"Y"};
  graph.declared["X"] = Decl(kFloat, {2, 3}, {"N", ""});
  graph.declared["W"] = Decl(kFloat, {3, 4});
  graph.declared["Y"] = UnknownDecl(kFloat);
  graph.nodes.push_back(Node("matmul", "MatMul", {"X", "W"}, {"Y"}));
  InferenceContext context(registry, adapter.CompileInference());
  ASSERT_TRUE(context.Build(graph));
  const TensorFact* output = context.GetFact("Y");
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->ExactShape(), std::optional<std::vector<int64_t>>({2, 4}));
  EXPECT_EQ(output->dtype, kFloat);
  EXPECT_FALSE(output->compile_values.has_value());
  EXPECT_FALSE(graph.declared["Y"].rank_known);  // Overlay, not original graph mutation.

  OrtNodeUnitIODef copied{"Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{-1, 4}, std::nullopt};
  qnn::RefineCompileShape(copied, context);
  EXPECT_EQ(copied.shape, output->ExactShape());  // Capability and Compose use this same helper.
  copied.shape = std::vector<int64_t>{7, 4};
  qnn::RefineCompileShape(copied, context);
  EXPECT_EQ(copied.shape, std::optional<std::vector<int64_t>>({7, 4}));
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherReusesCompleteCoreFacts) {
  const RuleRegistry registry;
  bool invoked = false;
  StandardInference service = [&](const InferenceNode&, gsl::span<const std::optional<TensorFact>>,
                                  gsl::span<const int32_t>,
                                  std::vector<std::optional<TensorFact>>&, std::string&) {
    invoked = true;
    return false;
  };
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.declared["X"] = Decl(9, {2, 3});
  graph.declared["Y"] = Decl(9, {2, 3});
  graph.nodes.push_back(Node("not", "Not", {"X"}, {"Y"}));
  InferenceContext context(registry, service);
  ASSERT_TRUE(context.Build(graph));
  EXPECT_FALSE(invoked);
  graph.declared.erase("Y");
  ASSERT_TRUE(context.Build(graph));
  EXPECT_TRUE(invoked);
  ASSERT_NE(context.GetFact("Y"), nullptr);
  EXPECT_FALSE(context.GetFact("Y")->rank_known);
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherPreservesCoreNodeOrder) {
  const RuleRegistry registry;
  std::vector<std::string> visited;
  InferenceContext context(registry, [&](const InferenceNode& node,
                                         gsl::span<const std::optional<TensorFact>> inputs,
                                         gsl::span<const int32_t>,
                                         std::vector<std::optional<TensorFact>>& outputs, std::string&) {
    visited.push_back(node.name);
    outputs[0] = inputs[0];
    return true;
  });
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.declared["X"] = Decl(kFloat, {2, 3});
  graph.nodes = {Node("a", "Identity", {"X"}, {"A"}),
                 Node("b", "Identity", {"X"}, {"B"}),
                 Node("c", "Identity", {"A"}, {"C"})};
  ASSERT_TRUE(context.Build(graph));
  EXPECT_EQ(visited, (std::vector<std::string>{"a", "b", "c"}));
  EXPECT_EQ(context.GetFact("B")->ExactShape(), std::vector<int64_t>({2, 3}));
  EXPECT_EQ(context.GetFact("C")->ExactShape(), std::vector<int64_t>({2, 3}));
}

TEST(QnnUnit_ShapeInferenceTest, EmptyRegistryUsesStandardShapeAndCastInference) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  for (const char* op : {"Identity", "Cast", "Transpose", "Shape", "Reshape"}) {
    EXPECT_EQ(registry.Find("", op, 13), nullptr);
  }
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.declared["X"] = Decl(kFloat, {2, 3});
  graph.declared["S"] = UnknownDecl(kDtypeInt64);
  graph.declared["I"] = UnknownDecl(kDtypeInt32);
  graph.nodes.push_back(Node("shape", "Shape", {"X"}, {"S"}));
  InferenceNode cast = Node("cast", "Cast", {"S"}, {"I"});
  cast.attributes["to"].i = kDtypeInt32;
  graph.nodes.push_back(cast);
  InferenceContext context(registry, adapter.CompileInference());
  ASSERT_TRUE(context.Build(graph));
  EXPECT_EQ(context.GetFact("S")->ExactShape(), std::vector<int64_t>({2}));
  EXPECT_EQ(context.GetFact("I")->ExactShape(), std::vector<int64_t>({2}));
  EXPECT_EQ(context.GetFact("I")->dtype, kDtypeInt32);
  EXPECT_FALSE(context.GetFact("S")->compile_values.has_value());
  EXPECT_FALSE(context.GetFact("I")->compile_values.has_value());
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherMergesSupplementAfterStandardInference) {
  bool standard_called = false;
  RuleRegistry registry;
  registry.Register("test", "Supplement", 1, 1,
                    [&](RuleContext&, std::vector<std::optional<TensorFact>>& outputs) {
                      EXPECT_TRUE(standard_called);
                      TensorFact supplement;
                      supplement.compile_values = std::vector<int64_t>{2, 3};
                      outputs[0] = supplement;
                      return true;
                    });
  StandardInference standard = [&](const InferenceNode&, gsl::span<const std::optional<TensorFact>>,
                                   gsl::span<const int32_t>,
                                   std::vector<std::optional<TensorFact>>& outputs, std::string&) {
    standard_called = true;
    outputs[0] = Decl(kDtypeInt64, {2});
    return true;
  };
  InferenceGraph graph;
  graph.scope = "main";
  graph.declared["Y"] = UnknownDecl(kDtypeInt64);
  graph.nodes.push_back(Node("supplement", "Supplement", {}, {"Y"}, 1, "test"));
  InferenceContext context(registry, standard);
  ASSERT_TRUE(context.Build(graph));
  EXPECT_TRUE(standard_called);
  const TensorFact* output = context.GetFact("Y");
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->ExactShape(), std::vector<int64_t>({2}));
  EXPECT_EQ(output->dtype, kDtypeInt64);
  ASSERT_TRUE(output->compile_values.has_value());
  EXPECT_EQ(*output->compile_values, std::vector<int64_t>({2, 3}));
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherRejectsConflictingSupplement) {
  RuleRegistry registry;
  registry.Register("test", "Supplement", 1, 1,
                    [](RuleContext&, std::vector<std::optional<TensorFact>>& outputs) {
                      TensorFact supplement = Decl(kDtypeInt64, {-1});
                      supplement.dims[0] = Dim::Capacity(7);
                      supplement.padding = Padding::Fill(-1);
                      outputs[0] = supplement;
                      return true;
                    });
  StandardInference standard = [](const InferenceNode&, gsl::span<const std::optional<TensorFact>>,
                                  gsl::span<const int32_t>,
                                  std::vector<std::optional<TensorFact>>& outputs, std::string&) {
    outputs[0] = Decl(kDtypeInt64, {6});
    return true;
  };
  InferenceGraph graph;
  graph.scope = "main";
  graph.declared["Y"] = UnknownDecl(kDtypeInt64);
  graph.nodes.push_back(Node("supplement", "Supplement", {}, {"Y"}, 1, "test"));
  InferenceContext context(registry, standard);
  ASSERT_TRUE(context.Build(graph));
  EXPECT_EQ(context.GetFact("Y")->ExactShape(), std::vector<int64_t>({6}));
  EXPECT_EQ(context.GetFact("Y")->padding.kind, Padding::Kind::kNone);
  EXPECT_TRUE(std::any_of(context.Diagnostics().begin(), context.Diagnostics().end(),
                          [](const InferenceDiagnostic& diagnostic) {
                            return diagnostic.severity == InferenceSeverity::kMismatch;
                          }));
}

TEST(QnnUnit_ShapeInferenceTest, StandardAdapterUsesImmutableControlValuesOnly) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;  // No local Reshape formula: exercise the actual standard service.
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.declared["X"] = Decl(kFloat, {2, 3});
  graph.initializers.push_back(IntInit("target", {3, 2}));
  graph.declared["Y"] = UnknownDecl(kFloat);
  graph.nodes.push_back(Node("reshape", "Reshape", {"X", "target"}, {"Y"}, 14));
  InferenceContext context(registry, adapter.CompileInference());
  ASSERT_TRUE(context.Build(graph));
  ASSERT_NE(context.GetFact("Y"), nullptr);
  EXPECT_EQ(context.GetFact("Y")->ExactShape(), std::optional<std::vector<int64_t>>({3, 2}));
  graph.initializers[0].immutable = false;
  ASSERT_TRUE(context.Build(graph));
  ASSERT_NE(context.GetFact("Y"), nullptr);
  EXPECT_FALSE(context.GetFact("Y")->HasExactShape());
}

TEST(QnnUnit_ShapeInferenceTest, CapacityFeedsStandardInferenceWithoutFoldingRuntimeControls) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  TensorFact input = Decl(kDtypeInt64, {2, -1});
  input.dims[1] = Dim::Capacity(6);
  input.padding = Padding::Fill(-1);
  const InferenceNode transpose = Node("transpose", "Transpose", {"X"}, {"Y"});
  std::string diagnostic;
  std::vector<std::optional<TensorFact>> outputs;
  ASSERT_TRUE(adapter.InferCompileShapes(transpose, std::vector<std::optional<TensorFact>>{input},
                                         std::vector<int32_t>{kDtypeInt64}, outputs, diagnostic))
      << diagnostic;
  ASSERT_TRUE(outputs[0].has_value());
  EXPECT_EQ(outputs[0]->CompileShape(), std::vector<int64_t>({6, 2}));
  EXPECT_EQ(outputs[0]->padding, Padding::Unresolved());
  EXPECT_FALSE(outputs[0]->compile_values.has_value());
  EXPECT_EQ(input.dims[1], Dim::Capacity(6));

  TensorFact control = Decl(kDtypeInt64, {2});
  const InferenceNode reshape = Node("reshape", "Reshape", {"X", "target"}, {"Y"}, 14);
  ASSERT_TRUE(adapter.InferCompileShapes(reshape, std::vector<std::optional<TensorFact>>{Decl(kDtypeInt64, {3, 4}), control},
                                         std::vector<int32_t>{kDtypeInt64}, outputs, diagnostic))
      << diagnostic;
  ASSERT_TRUE(outputs[0].has_value());
  EXPECT_FALSE(outputs[0]->HasFixedShape());  // A fixed control tensor shape does not prove its values.
  EXPECT_FALSE(control.compile_values.has_value());
}

TEST(QnnUnit_ShapeInferenceTest, CapacityDownstreamNeedsQualifiedPaddingEvenWithStaticDeclarations) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  TensorFact input = Decl(9, {-1, 2});
  input.dims[0] = Dim::Capacity(6);
  input.padding = Padding::Fill(0);
  std::vector<std::optional<TensorFact>> outputs;
  std::string diagnostic;
  ASSERT_TRUE(adapter.InferCompileShapes(Node("not", "Not", {"X"}, {"Y"}), std::vector<std::optional<TensorFact>>{input},
                                         std::vector<int32_t>{9}, outputs, diagnostic))
      << diagnostic;
  ASSERT_TRUE(outputs[0].has_value());
  EXPECT_EQ(outputs[0]->dims[0], Dim::Exact(6));
  EXPECT_EQ(outputs[0]->dims[1], Dim::Exact(2));
  EXPECT_EQ(outputs[0]->padding.kind, Padding::Kind::kUnresolved);
  EXPECT_FALSE(outputs[0]->compile_values.has_value());

  RuleRegistry registry;
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.output_names = {"Y"};
  graph.declared["X"] = input;
  graph.declared["Y"] = Decl(9, {6, 2});
  graph.nodes.push_back(Node("not", "Not", {"X"}, {"Y"}));
  InferenceContext context(registry, adapter.CompileInference());
  ASSERT_TRUE(context.Build(graph));
  EXPECT_EQ(context.GetFact("Y")->CompileShape(), std::vector<int64_t>({6, 2}));
  EXPECT_EQ(context.GetFact("Y")->padding, Padding::Unresolved());
  ShapeContract contract;
  EXPECT_EQ(BuildPartitionContract(context, std::vector<PartitionIo>{{"X", 0}},
                                   std::vector<PartitionIo>{{"Y", 0}}, contract)
                .category,
            ContractErrorCategory::kCapacity);
  registry.Register("", "Not", 13, 13,
                    [](RuleContext&, std::vector<std::optional<TensorFact>>& out) {
                      out[0] = Decl(9, {6, 2});  // Synthetic qualification, not a production lowering.
                      out[0]->padding = Padding::Fill(1);
                      return true;
                    });
  ASSERT_TRUE(context.Build(graph));
  EXPECT_EQ(context.GetFact("Y")->padding, Padding::Fill(1));
  EXPECT_TRUE(BuildPartitionContract(context, std::vector<PartitionIo>{{"X", 0}},
                                     std::vector<PartitionIo>{{"Y", 0}}, contract)
                  .IsOK());
}

TEST(QnnUnit_ShapeInferenceTest, StandardAdapterRejectsUnsupportedViewsWithoutGuessing) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  InferenceNode node = Node("not", "Not", {"X"}, {"Y"});
  std::vector<std::optional<TensorFact>> outputs;
  std::string diagnostic;
  const std::vector<std::optional<TensorFact>> inputs{Decl(9, {2, 3})};
  const std::vector<int32_t> output_dtypes{9};
  node.attributes_complete = false;
  EXPECT_FALSE(adapter.InferCompileShapes(node, inputs, output_dtypes, outputs, diagnostic));
  EXPECT_FALSE(outputs[0].has_value());
  EXPECT_FALSE(diagnostic.empty());
  node.attributes_complete = true;
  node.domain = "unknown";
  EXPECT_FALSE(adapter.InferCompileShapes(node, inputs, output_dtypes, outputs, diagnostic));
  node.domain.clear();
  node.has_subgraphs = true;
  EXPECT_FALSE(adapter.InferCompileShapes(node, inputs, output_dtypes, outputs, diagnostic));
  node.has_subgraphs = false;
  EXPECT_FALSE(adapter.InferCompileShapes(node, inputs, std::vector<int32_t>{kDtypeUndefined}, outputs, diagnostic));
  EXPECT_FALSE(outputs[0].has_value());  // No first-input dtype guess.
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherDoesNotInventNonZeroBounds) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.declared["X"] = Decl(kFloat, {2, 3});
  graph.declared["Y"] = UnknownDecl(kDtypeInt64);
  graph.nodes.push_back(Node("nz", "NonZero", {"X"}, {"Y"}, 9));
  InferenceContext context(registry, adapter.CompileInference());
  ASSERT_TRUE(context.Build(graph));
  const TensorFact* output = context.GetFact("Y");
  ASSERT_NE(output, nullptr);
  ASSERT_TRUE(output->rank_known);
  ASSERT_EQ(output->dims.size(), 2u);
  EXPECT_EQ(output->dims[0], Dim::Exact(2));
  EXPECT_FALSE(output->dims[1].IsExact());
  EXPECT_FALSE(output->dims[1].IsCapacity());  // Standard inference supplies no capacity.
}

TEST(QnnUnit_ShapeInferenceTest, StandardDispatcherRebuildsAfterAttributeChanges) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X"};
  graph.declared["X"] = Decl(kFloat, {2, 3});
  graph.declared["Y"] = Decl(kFloat, {-1, -1});
  graph.nodes.push_back(Node("tr", "Transpose", {"X"}, {"Y"}));
  graph.nodes[0].attributes["perm"].ints = std::vector<int64_t>{1, 0};
  InferenceContext ctx(registry, adapter.CompileInference());
  ASSERT_TRUE(ctx.Build(graph));
  EXPECT_EQ(ctx.GetFact("Y")->ExactShape(), std::vector<int64_t>({3, 2}));

  graph.nodes[0].attributes["perm"].ints = std::vector<int64_t>{0, 1};
  ASSERT_TRUE(ctx.Build(graph));
  EXPECT_EQ(ctx.GetFact("Y")->ExactShape(), std::vector<int64_t>({2, 3}));

  // An unqualified view must not retain the previous exact result.
  graph.nodes[0].attributes_complete = false;
  ASSERT_TRUE(ctx.Build(graph));
  EXPECT_FALSE(ctx.GetFact("Y")->HasExactShape());
}

// Snapshot ownership does not depend on an operator-specific lowering.
TEST(QnnUnit_ShapeInferenceTest, SnapshotKeepsCapacityAndCompileKnownControls) {
  const RuleRegistry registry;
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"Y", "S"};
  TensorFact y = Decl(kDtypeInt64, {2, -1});
  y.dims[1] = Dim::Capacity(6);
  y.padding = Padding::Fill(-1);
  graph.declared["Y"] = y;
  TensorFact control = Decl(kDtypeInt64, {2});
  control.compile_values = std::vector<int64_t>{2, 6};
  graph.declared["S"] = control;

  InferenceSnapshot snapshot;
  {
    InferenceContext context(registry);
    ASSERT_TRUE(context.Build(graph));
    snapshot = context.Snapshot();
  }
  const TensorFact* retained = snapshot.Find({"main", "Y"});
  ASSERT_NE(retained, nullptr);
  EXPECT_EQ(retained->dims[1], Dim::Capacity(6));
  EXPECT_FALSE(retained->HasExactShape());
  EXPECT_EQ(retained->CompileShape(), std::vector<int64_t>({2, 6}));
  EXPECT_EQ(retained->CapacityElementCount(), 12);
  EXPECT_EQ(retained->padding, Padding::Fill(-1));
  const TensorFact* shape_values = snapshot.Find({"main", "S"});
  ASSERT_NE(shape_values, nullptr);
  EXPECT_EQ(shape_values->ExactShape(), std::vector<int64_t>({2}));
  ASSERT_TRUE(shape_values->compile_values.has_value());
  EXPECT_EQ(*shape_values->compile_values, std::vector<int64_t>({2, 6}));
}

// Conflicting padding facts retain only the weaker claim.
TEST(QnnUnit_ShapeInferenceTest, PaddingFactsMergeConservatively) {
  TensorFact fact = Decl(kDtypeInt64, {-1, 2});
  fact.dims[0] = Dim::Capacity(6);
  fact.padding = Padding::Fill(-1);
  TensorFact incoming = fact;
  std::string reason;
  ASSERT_TRUE(MergeFacts(fact, incoming, reason)) << reason;
  EXPECT_EQ(fact.padding, Padding::Fill(-1));
  incoming.padding = Padding::Fill(0);
  ASSERT_TRUE(MergeFacts(fact, incoming, reason)) << reason;
  EXPECT_EQ(fact.padding, Padding::Unspecified());
  EXPECT_EQ(fact.dims[0], Dim::Capacity(6));
  incoming.padding = Padding::Unresolved();
  ASSERT_TRUE(MergeFacts(fact, incoming, reason)) << reason;
  EXPECT_EQ(fact.padding, Padding::Unresolved());
}

TEST(QnnUnit_ShapeInferenceTest, StandardInferenceSpecializesExactChain) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  InferenceContext ctx(registry, adapter.CompileInference());
  ASSERT_TRUE(ctx.Build(StaticChainGraph(2)));
  const TensorFact* y = ctx.GetFact("Y");
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(y->ExactShape(), std::vector<int64_t>({2, 12}));
  // The original declaration of X is not rewritten.
  const TensorFact* x = ctx.GetFact("X");
  ASSERT_NE(x, nullptr);
  EXPECT_EQ(x->CompileShape(), std::vector<int64_t>({2, 3, 4}));
}

TEST(QnnUnit_ShapeInferenceTest, SpecializedInputsInIsolatedContexts) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  InferenceContext ctx2(registry, adapter.CompileInference());
  InferenceContext ctx4(registry, adapter.CompileInference());
  ASSERT_TRUE(ctx2.Build(StaticChainGraph(2)));
  ASSERT_TRUE(ctx4.Build(StaticChainGraph(4)));
  EXPECT_EQ(ctx2.GetFact("Y")->ExactShape(), std::vector<int64_t>({2, 12}));
  EXPECT_EQ(ctx4.GetFact("Y")->ExactShape(), std::vector<int64_t>({4, 12}));
  EXPECT_EQ(ctx2.GetFact("X")->dims[0].symbol, "N");

  // Unresolved symbols are preserved, never guessed as 1.
  InferenceContext unresolved(registry, adapter.CompileInference());
  ASSERT_TRUE(unresolved.Build(StaticChainGraph()));
  EXPECT_EQ(unresolved.GetFact("X")->dims[0], Dim::Symbolic("N"));
  EXPECT_FALSE(unresolved.GetFact("Y")->HasExactShape());
}

// A rule that disagrees with the graph keeps the declaration and is not fatal.
TEST(QnnUnit_ShapeInferenceTest, RuleDisagreeingWithDeclarationKeepsDeclaration) {
  RuleRegistry registry;
  registry.Register("test", "Conflict", 1, 1,
                    [](RuleContext&, std::vector<std::optional<TensorFact>>& outputs) {
                      outputs[0] = Decl(kFloat, {2, 12});
                      return true;
                    });
  InferenceGraph graph;
  graph.scope = "main";
  graph.declared["Y"] = Decl(kFloat, {3, 8});
  graph.nodes.push_back(Node("conflict", "Conflict", {}, {"Y"}, 1, "test"));
  InferenceContext context(registry);
  EXPECT_TRUE(context.Build(graph));
  EXPECT_FALSE(context.HasConflict());
  EXPECT_EQ(context.GetFact("Y")->ExactShape(), std::vector<int64_t>({3, 8}));
  const auto& diagnostics = context.Diagnostics();
  EXPECT_TRUE(std::any_of(diagnostics.begin(), diagnostics.end(), [](const InferenceDiagnostic& diagnostic) {
    return diagnostic.severity == InferenceSeverity::kMismatch && diagnostic.value_or_node == "conflict";
  }));
}

// Missing rules keep declarations; overridable initializers are never folded.
TEST(QnnUnit_ShapeInferenceTest, MissingRuleAndOverridableInitializerStayUnresolved) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.declared["X"] = Decl(kFloat, {2, 6});
  g.declared["U"] = UnknownDecl(kFloat);
  g.declared["R"] = UnknownDecl(kFloat);
  g.initializers.push_back(IntInit("shape", {3, 4}, /*immutable=*/false));
  g.nodes.push_back(Node("unknown_op", "NoSuchOp", {"X"}, {"U"}));
  g.nodes.push_back(Node("rs", "Reshape", {"X", "shape"}, {"R"}, 14));
  InferenceContext ctx(registry, adapter.CompileInference());
  ASSERT_TRUE(ctx.Build(g));
  EXPECT_FALSE(ctx.GetFact("U")->rank_known);
  EXPECT_FALSE(ctx.GetFact("shape")->compile_values.has_value());
  const TensorFact* r = ctx.GetFact("R");
  EXPECT_TRUE(r == nullptr || !r->HasExactShape());
}

TEST(QnnUnit_ShapeInferenceTest, OverridableInitializerDiscardsInheritedCompileValues) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"X", "target"};
  graph.declared["X"] = Decl(kFloat, {2, 3});
  graph.declared["target"] = Decl(kDtypeInt64, {2});
  graph.declared["Y"] = UnknownDecl(kFloat);
  graph.initializers.push_back(IntInit("target", {3, 2}, false));
  graph.nodes.push_back(Node("reshape", "Reshape", {"X", "target"}, {"Y"}, 14));
  InferenceSnapshot inherited;
  TensorFact target = graph.declared["target"];
  target.compile_values = std::vector<int64_t>{3, 2};
  inherited.facts.emplace(ValueId{"main", "target"}, target);
  InferenceContext context(registry, adapter.CompileInference());
  ASSERT_TRUE(context.Build(graph, &inherited));
  EXPECT_FALSE(context.GetFact("target")->compile_values.has_value());
  EXPECT_FALSE(context.GetFact("Y")->HasFixedShape());
}

TEST(QnnUnit_ShapeInferenceTest, RebuildRecomputesGraphAndInputDependentFacts) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;
  const InferenceGraph graph = StaticChainGraph(2);
  InferenceContext ctx(registry, adapter.CompileInference());
  ASSERT_TRUE(ctx.Build(graph));
  EXPECT_EQ(ctx.GetFact("T")->ExactShape(), std::vector<int64_t>({2, 4, 3}));
  EXPECT_EQ(ctx.GetFact("Y")->ExactShape(), std::vector<int64_t>({2, 12}));

  InferenceGraph changed = graph;
  changed.nodes[0].attributes["perm"].ints = std::vector<int64_t>{0, 1, 2};  // Layout change.
  ASSERT_TRUE(ctx.Build(changed));
  EXPECT_EQ(ctx.GetFact("T")->ExactShape(), std::vector<int64_t>({2, 3, 4}));

  changed.declared["X"] = Decl(kFloat, {4, 3, 4}, {"N", "", ""});
  ASSERT_TRUE(ctx.Build(changed));
  EXPECT_EQ(ctx.GetFact("T")->ExactShape(), std::vector<int64_t>({4, 3, 4}));
  EXPECT_EQ(ctx.GetFact("Y")->ExactShape(), std::vector<int64_t>({4, 12}));

  changed.declared["X"] = Decl(kFloat, {-1, 3, 4}, {"N", "", ""});
  ASSERT_TRUE(ctx.Build(changed));
  EXPECT_EQ(ctx.GetFact("X")->dims[0], Dim::Symbolic("N"));
  EXPECT_FALSE(ctx.GetFact("Y")->HasExactShape());

  // Changing initializer mutability also discards previously folded contents/results.
  changed.declared["X"] = Decl(kFloat, {4, 3, 4}, {"N", "", ""});
  changed.initializers[0].immutable = false;
  ASSERT_TRUE(ctx.Build(changed));
  EXPECT_FALSE(ctx.GetFact("shape")->compile_values.has_value());
  EXPECT_FALSE(ctx.GetFact("Y")->HasExactShape());
  ctx.Invalidate();
  EXPECT_EQ(ctx.GetFact("T"), nullptr);
}

TEST(QnnUnit_ShapeInferenceTest, NestedGraphWithoutRuleRemainsUnresolved) {
  qnn::OrtShapeInference adapter(Ort::GetApi());
  const RuleRegistry registry;

  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.declared["X"] = Decl(kFloat, {2, 5});
  g.declared["outer"] = UnknownDecl(kFloat);
  g.declared["W"] = UnknownDecl(kFloat);
  g.nodes.push_back(Node("id", "Identity", {"X"}, {"outer"}));
  InferenceNode wrap = Node("wrap", "Loop", {}, {"W"});
  wrap.has_subgraphs = true;
  g.nodes.push_back(wrap);

  InferenceContext ctx(registry, adapter.CompileInference());
  ASSERT_TRUE(ctx.Build(g));
  ASSERT_NE(ctx.GetFact("outer"), nullptr);
  EXPECT_EQ(ctx.GetFact("outer")->ExactShape(), std::vector<int64_t>({2, 5}));
  ASSERT_NE(ctx.GetFact("W"), nullptr);
  EXPECT_FALSE(ctx.GetFact("W")->HasExactShape());
  EXPECT_TRUE(std::any_of(ctx.Diagnostics().begin(), ctx.Diagnostics().end(), [](const InferenceDiagnostic& diagnostic) {
    return diagnostic.severity == InferenceSeverity::kUnresolved && diagnostic.value_or_node == "wrap";
  }));
}

namespace {

// Synthetic full-graph metadata; no production dynamic operator is needed for contract tests.
struct HandoffFixture {
  RuleRegistry registry;
  qnn::OrtShapeInference adapter{Ort::GetApi()};
  InferenceSnapshot snapshot;

  HandoffFixture() {
    registry.Register("", "Identity", 13, 13,
                      [](RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
                        outputs[0] = *ctx.Input(0);  // Synthetic padding qualification.
                        outputs[0]->padding = Padding::Unspecified();
                        return true;
                      });
    InferenceGraph graph;
    graph.scope = "main";
    graph.input_names = {"I"};
    TensorFact input = Decl(kDtypeInt64, {-1, 2});
    input.dims[0] = Dim::Capacity(6);
    input.padding = Padding::Fill(-1);
    graph.declared["I"] = input;
    InferenceContext full(registry);
    EXPECT_TRUE(full.Build(graph));
    snapshot = full.Snapshot();
  }

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(HandoffFixture);

  static InferenceGraph Partition() {
    InferenceGraph graph;
    graph.scope = "main";
    graph.input_names = {"I"};
    graph.output_names = {"Z"};
    graph.declared["I"] = Decl(kDtypeInt64, {-1, 2});
    graph.declared["Z"] = UnknownDecl(kDtypeInt64);
    graph.nodes.push_back(Node("id", "Identity", {"I"}, {"Z"}));
    return graph;
  }
};

}  // namespace

TEST(QnnUnit_ShapeContractTest, InheritedCapacityIsFixedAtRun) {
  HandoffFixture fixture;
  ShapeContract contract;
  {
    InferenceContext partition(fixture.registry, fixture.adapter.CompileInference());
    ASSERT_TRUE(partition.Build(HandoffFixture::Partition(), &fixture.snapshot));
    const TensorFact* i = partition.GetFact("I");
    ASSERT_NE(i, nullptr);
    EXPECT_EQ(i->dims[0], Dim::Capacity(6));
    ContractStatus status = BuildPartitionContract(partition, std::vector<PartitionIo>{{"I", 0}},
                                                   std::vector<PartitionIo>{{"Z", 0}}, contract);
    ASSERT_TRUE(status.IsOK()) << status.ToString();
  }  // Partition compile context destroyed before any Run check.

  // The fixed padded extent survives the compile context, with no runtime count identity.
  ASSERT_EQ(contract.inputs.size(), 1u);
  EXPECT_EQ(contract.inputs[0].dims[0].kind, Dim::Kind::kCapacity);
  EXPECT_EQ(contract.inputs[0].dims[0].value, 6);
  EXPECT_EQ(contract.inputs[0].padding, Padding::Fill(-1));  // Inherited with the capacity.
  ASSERT_EQ(contract.outputs.size(), 1u);
  EXPECT_EQ(FixedShape(contract.outputs[0].dims), std::vector<int64_t>({6, 2}));

  EXPECT_TRUE(ValidateRunInput(contract, 0, kDtypeInt64, std::vector<int64_t>{6, 2}).IsOK());
  // A padded input's extent never encodes the actual count; it must match the capacity.
  EXPECT_EQ(ValidateRunInput(contract, 0, kDtypeInt64, std::vector<int64_t>{3, 2}).category, ContractErrorCategory::kBinding);
  EXPECT_EQ(ValidateRunInput(contract, 0, kDtypeInt64, std::vector<int64_t>{6, 3}).category, ContractErrorCategory::kBinding);
  EXPECT_EQ(ValidateRunInput(contract, 0, kFloat, std::vector<int64_t>{6, 2}).category, ContractErrorCategory::kBinding);
}

TEST(QnnUnit_ShapeContractTest, PartitionWithoutInheritedBoundIsNotInvented) {
  const RuleRegistry registry;
  InferenceContext partition(registry);
  ASSERT_TRUE(partition.Build(HandoffFixture::Partition(), /*inherited=*/nullptr));
  ShapeContract contract;
  ContractStatus status = BuildPartitionContract(partition, std::vector<PartitionIo>{{"I", 0}},
                                                 std::vector<PartitionIo>{{"Z", 0}}, contract);
  EXPECT_EQ(status.category, ContractErrorCategory::kContract);
}

TEST(QnnUnit_ShapeContractTest, InheritedContradictionFailsRevalidation) {
  HandoffFixture fixture;
  InferenceGraph p = HandoffFixture::Partition();
  p.declared["I"] = Decl(kDtypeInt64, {-1, 3});  // Changed layout: axis 1 no longer matches.
  InferenceContext partition(fixture.registry, fixture.adapter.CompileInference());
  EXPECT_FALSE(partition.Build(p, &fixture.snapshot));
  EXPECT_NE(partition.ConflictSummary().find("inherited"), std::string::npos);
}

TEST(QnnUnit_ShapeContractTest, EveryDimNeedsExactValueOrCapacity) {
  HandoffFixture fixture;
  InferenceContext context(fixture.registry, fixture.adapter.CompileInference());
  ASSERT_TRUE(context.Build(HandoffFixture::Partition(), &fixture.snapshot));
  ShapeContract contract;
  ContractStatus status = BuildPartitionContract(context, std::vector<PartitionIo>{{"I", 0}},
                                                 std::vector<PartitionIo>{{"Z", 0}}, contract);
  ASSERT_TRUE(status.IsOK()) << status.ToString();
  EXPECT_EQ(FixedShape(contract.outputs[0].dims), std::vector<int64_t>({6, 2}));

  // Invalid capacities and unresolved dimensions cannot become fixed I/O.
  for (const Dim& bad : {Dim::Capacity(-1), Dim::Symbolic("N"), Dim::Unknown()}) {
    ShapeContract manual;
    manual.inputs.push_back({"A", 0, kFloat, {Dim::Exact(2)}});
    manual.outputs.push_back({"O", 0, kFloat, {bad}, bad.IsCapacity() ? Padding::Unspecified() : Padding{}});
    const ContractStatus status = manual.Validate();
    EXPECT_EQ(status.category,
              bad.kind == Dim::Kind::kCapacity ? ContractErrorCategory::kCapacity : ContractErrorCategory::kContract)
        << bad.ToString();
    EXPECT_EQ(status.ToString().rfind(bad.kind == Dim::Kind::kCapacity ? "[shape capacity]" : "[shape contract]", 0), 0u);
  }
  // Capacity dimensions require explicit padding; downstream fixed shapes may also be padded.
  ShapeContract no_tail;
  no_tail.outputs.push_back({"O", 0, kFloat, {Dim::Capacity(6)}});
  EXPECT_EQ(no_tail.Validate().category, ContractErrorCategory::kContract);
  ShapeContract stray_tail;
  stray_tail.outputs.push_back({"O", 0, kFloat, {Dim::Exact(6)}, Padding::Fill(0)});
  EXPECT_TRUE(stray_tail.Validate().IsOK());
  stray_tail.outputs[0].padding = Padding::Unresolved();
  EXPECT_EQ(stray_tail.Validate().category, ContractErrorCategory::kCapacity);
  ShapeContract restored;
  EXPECT_EQ(DeserializeContract(SerializeContract(stray_tail), restored).category, ContractErrorCategory::kArtifact);

  ShapeContract duplicate;
  duplicate.inputs.push_back({"A", 0, kFloat, {Dim::Exact(2)}});
  duplicate.inputs.push_back({"B", 0, kFloat, {Dim::Exact(2)}});
  EXPECT_EQ(duplicate.Validate().category, ContractErrorCategory::kContract);
}

TEST(QnnUnit_ShapeContractTest, SerializationRoundTripAndRejection) {
  HandoffFixture fixture;
  InferenceContext partition(fixture.registry, fixture.adapter.CompileInference());
  ASSERT_TRUE(partition.Build(HandoffFixture::Partition(), &fixture.snapshot));
  ShapeContract contract;
  ASSERT_TRUE(BuildPartitionContract(partition, std::vector<PartitionIo>{{"I", 0}},
                                     std::vector<PartitionIo>{{"Z", 0}}, contract)
                  .IsOK());
  contract.graph_name = "QNN_graph_0";
  contract.backend = "HTP";
  contract.signature.inputs.push_back({"X", kFloat, {2, 3}, {"", ""}});
  contract.physical.push_back({"I", true, 0x0308, {6, 2}});
  contract.physical.push_back({"Z", false, 0x0308, {6, 2}});

  const std::string text = SerializeContract(contract);
  const auto encoded_dims = nlohmann::json::parse(text)["inputs"][0]["dims"][0];
  EXPECT_EQ(encoded_dims, (nlohmann::json{{"k", "p"}, {"v", 6}}));
  ShapeContract restored;
  ContractStatus status = DeserializeContract(text, restored);
  ASSERT_TRUE(status.IsOK()) << status.ToString();
  EXPECT_EQ(SerializeContract(restored), text);
  EXPECT_TRUE(ValidatePhysicalBindings(restored, contract.physical).IsOK());

  // The restored contract checks fixed inputs without an inference context.
  EXPECT_TRUE(ValidateRunInput(restored, 0, kDtypeInt64, std::vector<int64_t>{6, 2}).IsOK());
  EXPECT_EQ(FixedShape(restored.outputs[0].dims), std::vector<int64_t>({6, 2}));
  EXPECT_EQ(restored.outputs[0].dims[0], contract.outputs[0].dims[0]);
  EXPECT_EQ(restored.inputs[0].padding, Padding::Fill(-1));
  EXPECT_EQ(restored.outputs[0].padding, Padding::Unspecified());
  EXPECT_NE(text.find("\"tail\":{\"k\":\"fill\",\"v\":-1"), std::string::npos) << text;

  auto expect_artifact_error = [](const std::string& corrupted) {
    ShapeContract out;
    EXPECT_EQ(DeserializeContract(corrupted, out).category, ContractErrorCategory::kArtifact) << corrupted;
  };
  // Unknown informative keys are ignored; only a version change is rejected.
  std::string extended = text;
  extended.insert(1, "\"future_note\":\"ignored\",");
  ShapeContract with_extra;
  EXPECT_TRUE(DeserializeContract(extended, with_extra).IsOK());

  expect_artifact_error("{not json");
  expect_artifact_error("{}");
  std::string bumped = text;
  bumped.replace(bumped.find("\"version\":1"), 11, "\"version\":99");
  expect_artifact_error(bumped);
  auto unbounded = nlohmann::json::parse(text);  // A padded dim without its fixed extent.
  unbounded["inputs"][0]["dims"][0].erase("v");
  expect_artifact_error(unbounded.dump());
  auto unsupported_version = nlohmann::json::parse(text);
  unsupported_version["version"] = 2;
  expect_artifact_error(unsupported_version.dump());
  auto malformed_dim = nlohmann::json::parse(text);
  malformed_dim["inputs"][0]["dims"][0] = {{"k", "c"}, {"id", "count"}, {"b", 6}};
  expect_artifact_error(malformed_dim.dump());
  malformed_dim["inputs"][0]["dims"][0] = {{"k", "p"}, {"v", 6}, {"b", 3}};
  expect_artifact_error(malformed_dim.dump());
  std::string unknown_tail = text;
  unknown_tail.replace(unknown_tail.find("\"fill\""), 6, "\"zero\"");
  expect_artifact_error(unknown_tail);
  std::string no_tail = text;  // A padded dim without its tail semantics.
  const size_t tail_begin = no_tail.find(",\"tail\":");
  no_tail.erase(tail_begin, no_tail.find('}', tail_begin) + 1 - tail_begin);
  expect_artifact_error(no_tail);

  std::vector<PhysicalBinding> mismatched = contract.physical;
  mismatched[0].dims = {7, 2};
  EXPECT_EQ(ValidatePhysicalBindings(restored, mismatched).category, ContractErrorCategory::kArtifact);
}

TEST(QnnUnit_ShapeContractTest, DeserializationRejectsOutOfRangeIntegers) {
  ShapeContract contract;
  contract.graph_name = "QNN_graph_0";
  contract.backend = "HTP";
  contract.signature.inputs.push_back({"X", kFloat, {6, 2}, {"", ""}});
  contract.inputs.push_back({"X", 0, kFloat, {Dim::Exact(6), Dim::Exact(2)}});
  contract.outputs.push_back({"Y", 0, kFloat, {Dim::Capacity(6), Dim::Exact(2)}, Padding::Unspecified()});
  contract.physical = {{"X", true, 0x0308, {6, 2}}, {"Y", false, 0x0308, {6, 2}}};
  const nlohmann::json encoded = nlohmann::json::parse(SerializeContract(contract));
  ShapeContract restored;
  ASSERT_TRUE(DeserializeContract(encoded.dump(), restored).IsOK());
  ASSERT_TRUE(ValidatePhysicalBindings(restored, contract.physical).IsOK());

  auto expect_rejected = [&](const char* path, const nlohmann::json& value) {
    SCOPED_TRACE(path);
    SCOPED_TRACE(value.dump());
    nlohmann::json corrupted = encoded;
    corrupted[nlohmann::json::json_pointer(path)] = value;
    ShapeContract out;
    EXPECT_EQ(DeserializeContract(corrupted.dump(), out).category, ContractErrorCategory::kArtifact);
  };

  // These values used to narrow to an otherwise valid dimension or dtype.
  expect_rejected("/physical/0/dims/0", (uint64_t{1} << 32) + 6);
  expect_rejected("/inputs/0/dims/0/v", (uint64_t{1} << 32));
  expect_rejected("/outputs/0/dims/0/v", (uint64_t{1} << 32));
  for (const char* path : {"/signature/0/dtype", "/inputs/0/dtype", "/outputs/0/dtype", "/physical/0/qnn_dtype"}) {
    expect_rejected(path, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1);
    expect_rejected(path, static_cast<int64_t>(std::numeric_limits<int32_t>::min()) - 1);
    expect_rejected(path, (uint64_t{1} << 32) + kFloat);
    expect_rejected(path, std::numeric_limits<uint64_t>::max());
  }
  for (const char* path : {"/physical/0/dims/0", "/inputs/0/index", "/outputs/0/index"}) {
    expect_rejected(path, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1);
    expect_rejected(path, std::numeric_limits<uint64_t>::max());
    expect_rejected(path, -1);
  }
  for (const char* path : {"/signature/0/dims/0", "/inputs/0/dims/0/v", "/outputs/0/dims/0/v", "/version"}) {
    expect_rejected(path, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1);
    expect_rejected(path, std::numeric_limits<uint64_t>::max());
    expect_rejected(path, 6.0);
  }

  // Representable boundary values remain lossless; this tests decoding, not QNN allocation.
  nlohmann::json boundaries = encoded;
  boundaries["signature"][0]["dims"] = {std::numeric_limits<int64_t>::max(), -1};
  boundaries["inputs"][0]["dims"][0]["v"] = std::numeric_limits<uint32_t>::max();
  boundaries["outputs"][0]["dims"][0]["v"] = std::numeric_limits<uint32_t>::max();
  boundaries["inputs"][0]["index"] = std::numeric_limits<uint32_t>::max();
  boundaries["physical"][0]["dims"][0] = std::numeric_limits<uint32_t>::max();
  ASSERT_TRUE(DeserializeContract(boundaries.dump(), restored).IsOK());
  EXPECT_EQ(restored.signature.inputs[0].dims, std::vector<int64_t>({std::numeric_limits<int64_t>::max(), -1}));
  EXPECT_EQ(restored.inputs[0].dims[0].value, std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(restored.outputs[0].dims[0].value, std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(restored.inputs[0].ort_index, std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(restored.physical[0].dims[0], std::numeric_limits<uint32_t>::max());
}

TEST(QnnUnit_ShapeContractTest, RejectsElementCountOverflowButPreservesEmptyTensors) {
  const int64_t max_dim = std::numeric_limits<uint32_t>::max();
  ShapeContract contract;
  contract.outputs.push_back({"Y", 0, kFloat, {Dim::Exact(max_dim), Dim::Exact(max_dim)}});
  const auto status = contract.Validate();
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.message.find("element count overflows"), std::string::npos);
  ShapeContract restored;
  EXPECT_FALSE(DeserializeContract(SerializeContract(contract), restored).IsOK());
  contract.outputs[0].dims.push_back(Dim::Exact(0));
  EXPECT_TRUE(contract.Validate().IsOK());
}

TEST(QnnUnit_ShapeContractTest, BindToWrapperRebindsIndicesByName) {
  ShapeContract contract;
  contract.inputs.push_back({"a", 0, kFloat, {Dim::Exact(2)}});
  contract.inputs.push_back({"b", 2, kFloat, {Dim::Exact(3)}});                        // Index 1 was an initializer.
  contract.outputs.push_back({"o", 0, kFloat, {Dim::Capacity(6)}, Padding::Fill(0)});  // Padded output.
  ASSERT_TRUE(contract.Validate().IsOK());

  // The EPContext wrapper lists inputs in a different order without initializers.
  ASSERT_TRUE(BindToWrapper(contract, std::vector<IoContract>{{"b", 0, kFloat, {Dim::Exact(3)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                            std::vector<IoContract>{{"o", 0, kFloat, {Dim::Exact(6)}}})
                  .IsOK());
  EXPECT_EQ(contract.inputs[0].ort_index, 1u);
  EXPECT_EQ(contract.inputs[1].ort_index, 0u);

  // A padded output may keep the source model's dynamic declaration; the contract holds capacity. A
  // different numeric value is still rejected, and exact input dims must match exactly.
  for (const Dim& dynamic : {Dim::Symbolic("C"), Dim::Unknown()}) {
    ShapeContract padded = contract;
    EXPECT_TRUE(BindToWrapper(padded, std::vector<IoContract>{{"b", 0, kFloat, {Dim::Exact(3)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                              std::vector<IoContract>{{"o", 0, kFloat, {dynamic}}})
                    .IsOK())
        << dynamic.ToString();
  }
  ShapeContract wrong_capacity = contract;
  EXPECT_FALSE(BindToWrapper(wrong_capacity, std::vector<IoContract>{{"b", 0, kFloat, {Dim::Exact(3)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                             std::vector<IoContract>{{"o", 0, kFloat, {Dim::Exact(5)}}})
                   .IsOK());
  ShapeContract dynamic_exact = contract;
  EXPECT_FALSE(BindToWrapper(dynamic_exact, std::vector<IoContract>{{"b", 0, kFloat, {Dim::Unknown()}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                             std::vector<IoContract>{{"o", 0, kFloat, {Dim::Exact(6)}}})
                   .IsOK());

  ShapeContract other = contract;
  EXPECT_FALSE(BindToWrapper(other, std::vector<IoContract>{{"b", 0, kFloat, {Dim::Exact(4)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                             std::vector<IoContract>{{"o", 0, kFloat, {Dim::Exact(6)}}})
                   .IsOK());
  ShapeContract missing = contract;
  EXPECT_FALSE(BindToWrapper(missing, std::vector<IoContract>{{"a", 1, kFloat, {Dim::Exact(2)}}},
                             std::vector<IoContract>{{"o", 0, kFloat, {Dim::Exact(6)}}})
                   .IsOK());
}

TEST(QnnUnit_ShapeContractTest, BindToWrapperAcceptsWeakerExactOutputDeclarations) {
  ShapeContract contract;
  contract.inputs.push_back({"x", 0, kFloat, {Dim::Exact(6)}});
  contract.outputs.push_back({"y", 0, kFloat, {Dim::Exact(2), Dim::Exact(3)}});
  contract.physical = {{"x", true, 0, {6}}, {"y", false, 0, {2, 3}}};
  const std::vector<IoContract> inputs = contract.inputs;
  for (const Dim& weaker : {Dim::Unknown(), Dim::Symbolic("N")}) {
    ShapeContract restored = contract;
    ASSERT_TRUE(BindToWrapper(restored, inputs, std::vector<IoContract>{{"y", 0, kFloat, {weaker, Dim::Exact(3)}}}).IsOK());
    EXPECT_EQ(FixedShape(restored.outputs[0].dims), std::vector<int64_t>({2, 3}));
    EXPECT_TRUE(ValidatePhysicalBindings(restored, contract.physical).IsOK());
    auto mismatched = contract.physical;
    mismatched[1].dims = {3, 2};
    EXPECT_FALSE(ValidatePhysicalBindings(restored, mismatched).IsOK());
  }

  for (const IoContract& incompatible : std::vector<IoContract>{
           {"y", 0, kFloat, {Dim::Exact(3), Dim::Unknown()}},
           {"y", 0, kFloat, {Dim::Unknown()}},
           {"y", 0, kDtypeInt64, {Dim::Unknown(), Dim::Unknown()}}}) {
    ShapeContract restored = contract;
    EXPECT_EQ(BindToWrapper(restored, inputs, std::vector<IoContract>{incompatible}).category, ContractErrorCategory::kArtifact);
  }
  for (const Dim& weaker : {Dim::Unknown(), Dim::Symbolic("N")}) {
    ShapeContract restored = contract;
    EXPECT_EQ(BindToWrapper(restored, std::vector<IoContract>{{"x", 0, kFloat, {weaker}}}, contract.outputs).category,
              ContractErrorCategory::kArtifact);
  }
}

TEST(QnnUnit_ShapeContractTest, CompileSignatureKeepsUnresolvedDims) {
  const RuleRegistry registry;
  const InferenceGraph graph = StaticChainGraph();
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(graph));
  CompileSignature unresolved = DeriveCompileSignature(graph, ctx);
  ASSERT_EQ(unresolved.inputs.size(), 1u);
  EXPECT_TRUE(unresolved.inputs[0].rank_known);
  EXPECT_EQ(unresolved.inputs[0].dtype, kFloat);
  EXPECT_EQ(unresolved.inputs[0].dims, std::vector<int64_t>({-1, 3, 4}));

  const InferenceGraph specialized = StaticChainGraph(2);
  ASSERT_TRUE(ctx.Build(specialized));
  CompileSignature s = DeriveCompileSignature(specialized, ctx);
  ASSERT_EQ(s.inputs.size(), 1u);
  EXPECT_TRUE(s.inputs[0].rank_known);
  EXPECT_EQ(s.inputs[0].dims, std::vector<int64_t>({2, 3, 4}));
  EXPECT_EQ(s.inputs[0].symbols, std::vector<std::string>({"N", "", ""}));
}

TEST(QnnUnit_ShapeContractTest, UnknownRankIsNotScalarOrAnExactLegacyContract) {
  const RuleRegistry registry;
  InferenceGraph graph;
  graph.scope = "main";
  graph.input_names = {"unknown", "scalar"};
  TensorFact unknown;
  unknown.dtype = kFloat;
  graph.declared["unknown"] = unknown;
  unknown.rank_known = true;
  graph.declared["scalar"] = unknown;
  InferenceContext context(registry);
  ASSERT_TRUE(context.Build(graph));
  ShapeContract contract;
  contract.signature = DeriveCompileSignature(graph, context);
  ASSERT_EQ(contract.signature.inputs.size(), 2u);
  EXPECT_FALSE(contract.signature.inputs[0].rank_known);
  EXPECT_TRUE(contract.signature.inputs[1].rank_known);
  EXPECT_TRUE(contract.signature.inputs[0].dims.empty());
  EXPECT_TRUE(contract.signature.inputs[1].dims.empty());
  ShapeContract restored;
  ASSERT_TRUE(DeserializeContract(SerializeContract(contract), restored).IsOK());
  EXPECT_FALSE(restored.signature.inputs[0].rank_known);
  EXPECT_TRUE(restored.signature.inputs[1].rank_known);

  IoContract output{"y", 0, kFloat, {}};
  EXPECT_TRUE(qnn::MakeExactStaticShapeContract({}, std::vector<IoContract>{output}, contract).IsOK());
  output.rank_known = false;
  EXPECT_FALSE(qnn::MakeExactStaticShapeContract({}, std::vector<IoContract>{output}, contract).IsOK());

  contract = {};
  contract.inputs.push_back({"x", 0, kFloat, {Dim::Exact(6)}});
  contract.outputs.push_back({"y", 0, kFloat, {Dim::Exact(2), Dim::Exact(3)}});
  ASSERT_TRUE(BindToWrapper(contract, contract.inputs, std::vector<IoContract>{output}).IsOK());
  EXPECT_EQ(FixedShape(contract.outputs[0].dims), std::vector<int64_t>({2, 3}));
  IoContract input = contract.inputs[0];
  input.rank_known = false;
  EXPECT_FALSE(BindToWrapper(contract, std::vector<IoContract>{input}, std::vector<IoContract>{output}).IsOK());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
