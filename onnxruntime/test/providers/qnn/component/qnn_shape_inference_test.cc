// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component tests for builder/shape_inference/qnn_shape_inference.cc and qnn_shape_contract.cc
// (dynamic input shapes).

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/shape_inference/qnn_shape_contract.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"

namespace onnxruntime {
namespace test {

using namespace qnn::shape;

namespace {

constexpr int32_t kFloat = 1;

TensorFact Decl(int32_t dtype, const std::vector<int64_t>& dims, const std::vector<std::string>& symbols = {}) {
  TensorFact fact;
  fact.dtype = dtype;
  fact.rank_known = true;
  fact.declared_rank_known = true;
  fact.declared_dims = dims;
  for (size_t i = 0; i < dims.size(); ++i) {
    const std::string symbol = i < symbols.size() ? symbols[i] : "";
    fact.declared_symbols.push_back(symbol);
    fact.dims.push_back(dims[i] >= 0 ? Dim::Exact(dims[i]) : (symbol.empty() ? Dim::Unknown() : Dim::Symbolic(symbol)));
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

// X float32 [2,3] -> NonZero -> Y [2,C] -> Transpose -> I [C,2]; S = Shape(Y).
InferenceGraph DiagramExampleGraph() {
  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.output_names = {"I", "S"};
  g.declared["X"] = Decl(kFloat, {2, 3});
  g.declared["Y"] = UnknownDecl(kDtypeInt64);
  g.declared["I"] = UnknownDecl(kDtypeInt64);
  g.declared["S"] = UnknownDecl(kDtypeInt64);
  g.nodes.push_back(Node("nz", "NonZero", {"X"}, {"Y"}));
  InferenceNode transpose = Node("tr", "Transpose", {"Y"}, {"I"});
  transpose.attributes["perm"].ints = std::vector<int64_t>{1, 0};
  g.nodes.push_back(transpose);
  g.nodes.push_back(Node("shape", "Shape", {"Y"}, {"S"}));
  return g;
}

// X [N,3,4] -> Transpose(0,2,1) -> T -> Reshape(T, [0,-1]) -> R -> Identity -> Y
InferenceGraph StaticChainGraph(int64_t batch = -1) {
  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.output_names = {"Y"};
  g.declared["X"] = Decl(kFloat, {batch, 3, 4}, {"N", "", ""});
  g.initializers.push_back(IntInit("shape", {0, -1}));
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

// LWD diagram example: logical shapes keep C; P is a separate capacity fact.
TEST(QnnUnit_ShapeInferenceTest, CountIsNotReplacedByCapacity) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(DiagramExampleGraph(), {}, 0));

  const TensorFact* y = ctx.GetFact("Y");
  ASSERT_NE(y, nullptr);
  ASSERT_EQ(y->dims.size(), 2u);
  EXPECT_EQ(y->dims[0], Dim::Exact(2));
  EXPECT_EQ(y->dims[1].kind, Dim::Kind::kCount);
  EXPECT_EQ(y->dims[1].upper_bound, 6);
  EXPECT_FALSE(y->HasExactShape());

  const TensorFact* i = ctx.GetFact("I");
  ASSERT_NE(i, nullptr);
  EXPECT_EQ(i->ShapeString(), "[nonzero:Y<=6,2]");
  EXPECT_EQ(i->CapacityElementCount(), 12);

  // The tail travels with the count through Transpose; Shape(Y) has no padded region.
  EXPECT_EQ(y->padding, Padding::Fill(-1));
  EXPECT_EQ(i->padding, Padding::Fill(-1));

  // Shape(Y) has shape [2] but contents [2,C].
  const TensorFact* s = ctx.GetFact("S");
  ASSERT_NE(s, nullptr);
  EXPECT_EQ(s->ExactShape(), std::vector<int64_t>({2}));
  ASSERT_TRUE(s->values.has_value());
  EXPECT_EQ((*s->values)[0], Dim::Exact(2));
  EXPECT_EQ((*s->values)[1].kind, Dim::Kind::kCount);
  EXPECT_EQ(s->padding.kind, Padding::Kind::kNone);
}

// A fill value survives Reshape and integer Casts that represent it; any other Cast leaves the tail
// unspecified.
TEST(QnnUnit_ShapeInferenceTest, PaddingFollowsRulesConservatively) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceGraph g = DiagramExampleGraph();
  g.output_names = {"R", "I32", "F"};
  g.initializers.push_back(IntInit("flat", {-1}));
  g.nodes.push_back(Node("rs", "Reshape", {"I", "flat"}, {"R"}, 14));
  InferenceNode to_i32 = Node("c32", "Cast", {"I"}, {"I32"});
  to_i32.attributes["to"].i = kDtypeInt32;
  g.nodes.push_back(to_i32);
  InferenceNode to_float = Node("cf", "Cast", {"I"}, {"F"});
  to_float.attributes["to"].i = kFloat;
  g.nodes.push_back(to_float);
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(g, {}, 0));
  EXPECT_EQ(ctx.GetFact("R")->padding, Padding::Fill(-1));
  EXPECT_EQ(ctx.GetFact("I32")->padding, Padding::Fill(-1));
  EXPECT_EQ(ctx.GetFact("F")->padding, Padding::Unspecified());
}

namespace {
bool HasDiagnostic(const InferenceContext& ctx, InferenceSeverity severity) {
  return std::any_of(ctx.Diagnostics().begin(), ctx.Diagnostics().end(),
                     [severity](const InferenceDiagnostic& d) { return d.severity == severity; });
}

InferenceGraph NonZeroGraph(const TensorFact& x, const TensorFact& y_decl) {
  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.output_names = {"Y"};
  g.declared["X"] = x;
  g.declared["Y"] = y_decl;
  g.nodes.push_back(Node("", "NonZero", {"X"}, {"Y"}));  // Unnamed node: the count id uses the output.
  return g;
}
}  // namespace

// P comes only from proven extents; without one the count stays unbounded and unresolved.
TEST(QnnUnit_ShapeInferenceTest, NonZeroCapacityNeedsProvenExtents) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();

  InferenceContext scalar(registry);
  ASSERT_TRUE(scalar.Build(NonZeroGraph(Decl(kFloat, {}), UnknownDecl(kDtypeInt64)), {}, 0));
  EXPECT_EQ(scalar.GetFact("Y")->ShapeString(), "[0,nonzero:Y<=1]");
  EXPECT_EQ(scalar.GetFact("Y")->padding, Padding::Fill(-1));

  InferenceContext symbolic(registry);
  ASSERT_TRUE(symbolic.Build(NonZeroGraph(Decl(kFloat, {-1, 3}, {"N", ""}), UnknownDecl(kDtypeInt64)), {}, 0));
  const TensorFact* y = symbolic.GetFact("Y");
  ASSERT_EQ(y->dims.size(), 2u);
  EXPECT_EQ(y->dims[1].kind, Dim::Kind::kCount);
  EXPECT_FALSE(y->dims[1].upper_bound.has_value());
  EXPECT_TRUE(HasDiagnostic(symbolic, InferenceSeverity::kUnresolved));

  // A named-symbol seed (free-dimension override) proves the extent.
  InferenceSeeds seeds;
  seeds.symbols["N"] = 4;
  InferenceContext seeded(registry);
  ASSERT_TRUE(seeded.Build(NonZeroGraph(Decl(kFloat, {-1, 3}, {"N", ""}), UnknownDecl(kDtypeInt64)), seeds, 0));
  EXPECT_EQ(seeded.GetFact("Y")->dims[1].upper_bound, 12);

  InferenceContext unknown_rank(registry);
  ASSERT_TRUE(unknown_rank.Build(NonZeroGraph(UnknownDecl(kFloat), UnknownDecl(kDtypeInt64)), {}, 0));
  EXPECT_FALSE(unknown_rank.GetFact("Y")->rank_known);
}

// Only immutable contents fold to an exact count; overridable initializers stay run-dependent.
TEST(QnnUnit_ShapeInferenceTest, NonZeroFoldsOnlyImmutableValues) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  for (bool immutable : {true, false}) {
    InferenceGraph g;
    g.scope = "main";
    g.output_names = {"Y"};
    g.initializers.push_back(IntInit("v", {0, 3, 0, 5}, immutable));
    g.nodes.push_back(Node("nz", "NonZero", {"v"}, {"Y"}));
    InferenceContext ctx(registry);
    ASSERT_TRUE(ctx.Build(g, {}, 0));
    EXPECT_EQ(ctx.GetFact("Y")->ShapeString(), immutable ? "[1,2]" : "[1,nonzero:Y<=4]");
    // An exact count has no padded region.
    EXPECT_EQ(ctx.GetFact("Y")->padding, immutable ? Padding{} : Padding::Fill(-1));
  }
}

// The legacy static [rank,P] declaration is kept (with a warning); an unknown one is refined.
TEST(QnnUnit_ShapeInferenceTest, NonZeroDeclaredCapacityKeepsDeclaration) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();

  InferenceContext legacy(registry);
  ASSERT_TRUE(legacy.Build(NonZeroGraph(Decl(kFloat, {2, 3}), Decl(kDtypeInt64, {2, 6})), {}, 0));
  EXPECT_EQ(legacy.GetFact("Y")->ExactShape(), std::vector<int64_t>({2, 6}));
  EXPECT_TRUE(HasDiagnostic(legacy, InferenceSeverity::kMismatch));

  InferenceContext dynamic(registry);
  ASSERT_TRUE(dynamic.Build(NonZeroGraph(Decl(kFloat, {2, 3}), Decl(kDtypeInt64, {2, -1})), {}, 0));
  EXPECT_EQ(dynamic.GetFact("Y")->ShapeString(), "[2,nonzero:Y<=6]");
  EXPECT_FALSE(HasDiagnostic(dynamic, InferenceSeverity::kMismatch));
}

TEST(QnnUnit_ShapeInferenceTest, ExactReshapeInfersMinusOneAndKeepsDeclarations) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(StaticChainGraph(2), {}, 0));
  const TensorFact* y = ctx.GetFact("Y");
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(y->ExactShape(), std::vector<int64_t>({2, 12}));
  // The original declaration of X is not rewritten.
  const TensorFact* x = ctx.GetFact("X");
  ASSERT_NE(x, nullptr);
  EXPECT_EQ(x->declared_dims, std::vector<int64_t>({2, 3, 4}));
  EXPECT_EQ(x->provenance, Provenance::kGraphInput);
}

// Isolated contexts with different named seeds share one registry.
TEST(QnnUnit_ShapeInferenceTest, NamedSeedsInIsolatedContexts) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  const InferenceGraph graph = StaticChainGraph();
  InferenceContext ctx2(registry);
  InferenceContext ctx4(registry);
  InferenceSeeds seeds2;
  seeds2.symbols["N"] = 2;
  InferenceSeeds seeds4;
  seeds4.symbols["N"] = 4;
  ASSERT_TRUE(ctx2.Build(graph, seeds2, 0));
  ASSERT_TRUE(ctx4.Build(graph, seeds4, 0));
  EXPECT_EQ(ctx2.GetFact("Y")->ExactShape(), std::vector<int64_t>({2, 12}));
  EXPECT_EQ(ctx4.GetFact("Y")->ExactShape(), std::vector<int64_t>({4, 12}));
  EXPECT_NE(ctx2.Identity(), ctx4.Identity());
  EXPECT_EQ(ctx2.GetFact("X")->declared_symbols[0], "N");

  // Without a seed the symbol is preserved, never guessed as 1.
  InferenceContext unseeded(registry);
  ASSERT_TRUE(unseeded.Build(graph, {}, 0));
  EXPECT_EQ(unseeded.GetFact("Y")->dims[0], Dim::Symbolic("N"));
  EXPECT_FALSE(unseeded.GetFact("Y")->HasExactShape());
}

TEST(QnnUnit_ShapeInferenceTest, SeedContradictionsAreFatal) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  {
    InferenceContext ctx(registry);
    InferenceSeeds seeds;
    seeds.per_input["X"] = {2, 5, 4};  // Axis 1 is static 3.
    EXPECT_FALSE(ctx.Build(StaticChainGraph(), seeds, 0));
    EXPECT_TRUE(ctx.HasConflict());
    EXPECT_NE(ctx.ConflictSummary().find("contradicts static"), std::string::npos);
  }
  {
    // Repeated symbol N assigned different values through the per-input adapter.
    InferenceGraph g;
    g.scope = "main";
    g.input_names = {"A", "B"};
    g.declared["A"] = Decl(kFloat, {-1, 3}, {"N"});
    g.declared["B"] = Decl(kFloat, {-1, 4}, {"N"});
    InferenceContext ctx(registry);
    InferenceSeeds seeds;
    seeds.per_input["A"] = {2, 3};
    seeds.per_input["B"] = {5, 4};
    EXPECT_FALSE(ctx.Build(g, seeds, 0));
    EXPECT_NE(ctx.ConflictSummary().find("symbol N"), std::string::npos);
  }
}

// A rule that disagrees with the graph keeps the declaration and is not fatal.
TEST(QnnUnit_ShapeInferenceTest, RuleDisagreeingWithDeclarationKeepsDeclaration) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceGraph g = StaticChainGraph(2);
  g.declared["Y"] = Decl(kFloat, {3, 8});
  InferenceContext ctx(registry);
  EXPECT_TRUE(ctx.Build(g, {}, 0));
  EXPECT_FALSE(ctx.HasConflict());
  EXPECT_EQ(ctx.GetFact("Y")->ExactShape(), std::vector<int64_t>({3, 8}));
  const auto& diags = ctx.Diagnostics();
  EXPECT_TRUE(std::any_of(diags.begin(), diags.end(), [](const InferenceDiagnostic& d) {
    return d.severity == InferenceSeverity::kMismatch && d.value_or_node == "id";
  }));

  // An invalid Reshape target is also a mismatch: the output stays as declared.
  InferenceGraph bad = StaticChainGraph(2);
  bad.initializers[0].int64_data = std::vector<int64_t>{-1, -1};
  bad.declared["R"] = Decl(kFloat, {2, 12});
  InferenceContext bad_ctx(registry);
  EXPECT_TRUE(bad_ctx.Build(bad, {}, 0));
  EXPECT_EQ(bad_ctx.GetFact("R")->ExactShape(), std::vector<int64_t>({2, 12}));
}

// Cast keeps shape/control contents only when every value is representable in the target type.
TEST(QnnUnit_ShapeInferenceTest, CastKeepsOnlyRepresentableValues) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  auto cast_values = [&](std::vector<int64_t> values, int64_t to) {
    InferenceGraph g;
    g.scope = "main";
    g.initializers.push_back(IntInit("v", std::move(values)));
    InferenceNode cast = Node("cast", "Cast", {"v"}, {"o"});
    cast.attributes["to"].i = to;
    g.nodes.push_back(cast);
    InferenceContext ctx(registry);
    EXPECT_TRUE(ctx.Build(g, {}, 0));
    return ctx.GetFact("o")->values;
  };
  const auto in_range = cast_values({2, -3}, kDtypeInt32);
  ASSERT_TRUE(in_range.has_value());
  EXPECT_EQ((*in_range)[1], Dim::Exact(-3));
  EXPECT_FALSE(cast_values({std::numeric_limits<int64_t>::max()}, kDtypeInt32).has_value());
  EXPECT_TRUE(cast_values({std::numeric_limits<int64_t>::max()}, kDtypeInt64).has_value());
}

// Missing rules keep declarations; overridable initializers are never folded.
TEST(QnnUnit_ShapeInferenceTest, MissingRuleAndOverridableInitializerStayUnresolved) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.declared["X"] = Decl(kFloat, {2, 6});
  g.declared["U"] = UnknownDecl(kFloat);
  g.initializers.push_back(IntInit("shape", {3, 4}, /*immutable=*/false));
  g.nodes.push_back(Node("unknown_op", "NoSuchOp", {"X"}, {"U"}));
  g.nodes.push_back(Node("rs", "Reshape", {"X", "shape"}, {"R"}, 14));
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(g, {}, 0));
  EXPECT_FALSE(ctx.GetFact("U")->rank_known);
  EXPECT_FALSE(ctx.GetFact("shape")->values.has_value());
  const TensorFact* r = ctx.GetFact("R");
  EXPECT_TRUE(r == nullptr || !r->rank_known);
}

// Identity covers graph, seeds and settings.
TEST(QnnUnit_ShapeInferenceTest, InvalidationOnGraphSeedOrSettingsChange) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  const InferenceGraph graph = StaticChainGraph(2);
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(graph, {}, 7));
  const ContextIdentity same{FingerprintGraph(graph), FingerprintSeeds({}), 7};
  EXPECT_TRUE(ctx.IsValidFor(same));

  InferenceGraph changed = graph;
  changed.nodes[0].attributes["perm"].ints = std::vector<int64_t>{0, 1, 2};  // Layout change.
  EXPECT_FALSE(ctx.IsValidFor({FingerprintGraph(changed), FingerprintSeeds({}), 7}));
  InferenceSeeds seeds;
  seeds.symbols["N"] = 2;
  EXPECT_FALSE(ctx.IsValidFor({FingerprintGraph(graph), FingerprintSeeds(seeds), 7}));
  EXPECT_FALSE(ctx.IsValidFor({FingerprintGraph(graph), FingerprintSeeds({}), 8}));

  // Rebuilding after a change recomputes successors; no stale axis mapping survives.
  ASSERT_TRUE(ctx.Build(changed, {}, 7));
  EXPECT_EQ(ctx.GetFact("T")->ExactShape(), std::vector<int64_t>({2, 3, 4}));
  ctx.Invalidate();
  EXPECT_EQ(ctx.GetFact("T"), nullptr);
}

// Nested graphs resolve captured outer values through the scope chain.
TEST(QnnUnit_ShapeInferenceTest, NestedGraphCapturesOuterValues) {
  RuleRegistry registry = RuleRegistry::CreateDefault();
  registry.Register("test", "Wrap", 1, 1, [](RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
    std::vector<TensorFact> sub_outputs;
    ctx.InferSubgraph("body", {}, sub_outputs);
    outputs[0] = sub_outputs.at(0);
    return true;
  });

  auto body = std::make_shared<InferenceGraph>();
  body->scope = "main/wrap/body";
  body->output_names = {"inner"};
  InferenceNode transpose = Node("inner_tr", "Transpose", {"outer"}, {"inner"});
  transpose.attributes["perm"].ints = std::vector<int64_t>{1, 0};
  body->nodes.push_back(transpose);

  InferenceGraph g;
  g.scope = "main";
  g.input_names = {"X"};
  g.declared["X"] = Decl(kFloat, {2, 5});
  g.nodes.push_back(Node("id", "Identity", {"X"}, {"outer"}));
  InferenceNode wrap = Node("wrap", "Wrap", {}, {"W"}, 1, "test");
  wrap.subgraphs["body"] = body;
  g.nodes.push_back(wrap);

  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(g, {}, 0));
  EXPECT_EQ(ctx.GetFact("W")->ExactShape(), std::vector<int64_t>({5, 2}));
  EXPECT_EQ(ctx.GetFact(ValueId{"main/wrap/body", "inner"})->ExactShape(), std::vector<int64_t>({5, 2}));
}

namespace {

// Full graph: X -> NonZero -> Y -> Transpose -> I [C,2]; the receiving partition is
// I -> Identity -> Z and does not contain the producer.
struct HandoffFixture {
  RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceSnapshot snapshot;

  HandoffFixture() {
    InferenceContext full(registry);
    EXPECT_TRUE(full.Build(DiagramExampleGraph(), {}, 0));
    snapshot = full.Snapshot();
  }  // Full-graph context destroyed here; only the owned snapshot survives.

  static InferenceGraph Partition() {
    InferenceGraph p;
    p.scope = "main";
    p.input_names = {"I"};
    p.output_names = {"Z"};
    p.declared["I"] = Decl(kDtypeInt64, {-1, 2});
    p.nodes.push_back(Node("id", "Identity", {"I"}, {"Z"}));
    return p;
  }
};

}  // namespace

TEST(QnnUnit_ShapeContractTest, InheritedCapacityIsFixedAtRun) {
  HandoffFixture fixture;
  ShapeContract contract;
  {
    InferenceContext partition(fixture.registry);
    ASSERT_TRUE(partition.Build(HandoffFixture::Partition(), {}, 0, &fixture.snapshot));
    const TensorFact* i = partition.GetFact("I");
    ASSERT_NE(i, nullptr);
    EXPECT_EQ(i->provenance, Provenance::kInherited);
    EXPECT_EQ(i->dims[0].upper_bound, 6);
    ContractStatus status = BuildPartitionContract(partition, {{"I", 0}}, {{"Z", 0}}, contract);
    ASSERT_TRUE(status.IsOK()) << status.ToString();
  }  // Partition compile context destroyed before any Run check.

  // The padded dim keeps its original count id and capacity P; allocation uses P.
  ASSERT_EQ(contract.inputs.size(), 1u);
  EXPECT_EQ(contract.inputs[0].dims[0].kind, Dim::Kind::kCount);
  EXPECT_EQ(contract.inputs[0].dims[0].upper_bound, 6);
  EXPECT_EQ(contract.inputs[0].padding, Padding::Fill(-1));  // Inherited with the capacity.
  ASSERT_EQ(contract.outputs.size(), 1u);
  EXPECT_EQ(FixedShape(contract.outputs[0].dims), std::vector<int64_t>({6, 2}));

  EXPECT_TRUE(ValidateRunInput(contract, 0, kDtypeInt64, {6, 2}).IsOK());
  // A padded input's extent never encodes C: anything but P is rejected.
  EXPECT_EQ(ValidateRunInput(contract, 0, kDtypeInt64, {3, 2}).category, ContractErrorCategory::kBinding);
  EXPECT_EQ(ValidateRunInput(contract, 0, kDtypeInt64, {6, 3}).category, ContractErrorCategory::kBinding);
  EXPECT_EQ(ValidateRunInput(contract, 0, kFloat, {6, 2}).category, ContractErrorCategory::kBinding);
}

TEST(QnnUnit_ShapeContractTest, PartitionWithoutInheritedBoundIsNotInvented) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  InferenceContext partition(registry);
  ASSERT_TRUE(partition.Build(HandoffFixture::Partition(), {}, 0, /*inherited=*/nullptr));
  ShapeContract contract;
  ContractStatus status = BuildPartitionContract(partition, {{"I", 0}}, {{"Z", 0}}, contract);
  EXPECT_EQ(status.category, ContractErrorCategory::kContract);
}

TEST(QnnUnit_ShapeContractTest, InheritedContradictionFailsRevalidation) {
  HandoffFixture fixture;
  InferenceGraph p = HandoffFixture::Partition();
  p.declared["I"] = Decl(kDtypeInt64, {-1, 3});  // Changed layout: axis 1 no longer matches.
  InferenceContext partition(fixture.registry);
  EXPECT_FALSE(partition.Build(p, {}, 0, &fixture.snapshot));
  EXPECT_NE(partition.ConflictSummary().find("inherited"), std::string::npos);
}

TEST(QnnUnit_ShapeContractTest, EveryDimNeedsExactValueOrCapacity) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  // The producer is inside the partition: its output is exposed with fixed capacity P = 6.
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(DiagramExampleGraph(), {}, 0));
  ShapeContract contract;
  ContractStatus status = BuildPartitionContract(ctx, {{"X", 0}}, {{"I", 0}}, contract);
  ASSERT_TRUE(status.IsOK()) << status.ToString();
  EXPECT_EQ(FixedShape(contract.outputs[0].dims), std::vector<int64_t>({6, 2}));

  // An unbounded count is a capacity error; a dim with no exact value is a contract error.
  for (const Dim& bad : {Dim::Count("c", std::nullopt), Dim::Symbolic("N"), Dim::Unknown()}) {
    ShapeContract manual;
    manual.inputs.push_back({"A", 0, kFloat, {Dim::Exact(2)}});
    manual.outputs.push_back({"O", 0, kFloat, {bad}});
    const ContractStatus status = manual.Validate();
    EXPECT_EQ(status.category,
              bad.kind == Dim::Kind::kCount ? ContractErrorCategory::kCapacity : ContractErrorCategory::kContract)
        << bad.ToString();
    EXPECT_EQ(status.ToString().rfind(bad.kind == Dim::Kind::kCount ? "[shape capacity]" : "[shape contract]", 0), 0u);
  }
  // Padding must accompany a capacity dim, and only a capacity dim.
  ShapeContract no_tail;
  no_tail.outputs.push_back({"O", 0, kFloat, {Dim::Count("c", 6)}});
  EXPECT_EQ(no_tail.Validate().category, ContractErrorCategory::kContract);
  ShapeContract stray_tail;
  stray_tail.outputs.push_back({"O", 0, kFloat, {Dim::Exact(6)}, Padding::Fill(0)});
  EXPECT_EQ(stray_tail.Validate().category, ContractErrorCategory::kContract);

  ShapeContract duplicate;
  duplicate.inputs.push_back({"A", 0, kFloat, {Dim::Exact(2)}});
  duplicate.inputs.push_back({"B", 0, kFloat, {Dim::Exact(2)}});
  EXPECT_EQ(duplicate.Validate().category, ContractErrorCategory::kContract);
}

TEST(QnnUnit_ShapeContractTest, SerializationRoundTripAndRejection) {
  HandoffFixture fixture;
  InferenceContext partition(fixture.registry);
  ASSERT_TRUE(partition.Build(HandoffFixture::Partition(), {}, 0, &fixture.snapshot));
  ShapeContract contract;
  ASSERT_TRUE(BuildPartitionContract(partition, {{"I", 0}}, {{"Z", 0}}, contract).IsOK());
  contract.graph_name = "QNN_graph_0";
  contract.backend = "HTP";
  contract.signature.inputs.push_back({"X", kFloat, {2, 3}, {"", ""}});
  contract.physical.push_back({"I", true, 0x0308, {6, 2}});
  contract.physical.push_back({"Z", false, 0x0308, {6, 2}});

  const std::string text = SerializeContract(contract);
  ShapeContract restored;
  ContractStatus status = DeserializeContract(text, restored);
  ASSERT_TRUE(status.IsOK()) << status.ToString();
  EXPECT_EQ(SerializeContract(restored), text);
  EXPECT_TRUE(ValidatePhysicalBindings(restored, contract.physical).IsOK());

  // The restored contract checks inputs with no inference or compile context, and keeps the
  // original count id beside the capacity.
  EXPECT_TRUE(ValidateRunInput(restored, 0, kDtypeInt64, {6, 2}).IsOK());
  EXPECT_EQ(FixedShape(restored.outputs[0].dims), std::vector<int64_t>({6, 2}));
  EXPECT_EQ(restored.outputs[0].dims[0], contract.outputs[0].dims[0]);
  EXPECT_EQ(restored.inputs[0].padding, Padding::Fill(-1));
  EXPECT_EQ(restored.outputs[0].padding, Padding::Fill(-1));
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
  std::string unbounded = text;  // A padded dim without its capacity.
  unbounded.replace(unbounded.find("\"b\":6,"), 6, "");
  expect_artifact_error(unbounded);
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

TEST(QnnUnit_ShapeContractTest, BindToWrapperRebindsIndicesByName) {
  ShapeContract contract;
  contract.inputs.push_back({"a", 0, kFloat, {Dim::Exact(2)}});
  contract.inputs.push_back({"b", 2, kFloat, {Dim::Exact(3)}});                          // Index 1 was an initializer.
  contract.outputs.push_back({"o", 0, kFloat, {Dim::Count("c", 6)}, Padding::Fill(0)});  // Padded output.
  ASSERT_TRUE(contract.Validate().IsOK());

  // The EPContext wrapper lists inputs in a different order without initializers.
  ASSERT_TRUE(BindToWrapper(contract, {{"b", 0, kFloat, {Dim::Exact(3)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                            {{"o", 0, kFloat, {Dim::Exact(6)}}})
                  .IsOK());
  EXPECT_EQ(contract.inputs[0].ort_index, 1u);
  EXPECT_EQ(contract.inputs[1].ort_index, 0u);

  // A padded output may keep the source model's dynamic declaration; the contract holds P. A
  // different numeric value is still rejected, and exact dims must match exactly.
  for (const Dim& dynamic : {Dim::Symbolic("C"), Dim::Unknown()}) {
    ShapeContract padded = contract;
    EXPECT_TRUE(BindToWrapper(padded, {{"b", 0, kFloat, {Dim::Exact(3)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                              {{"o", 0, kFloat, {dynamic}}})
                    .IsOK())
        << dynamic.ToString();
  }
  ShapeContract wrong_capacity = contract;
  EXPECT_FALSE(BindToWrapper(wrong_capacity, {{"b", 0, kFloat, {Dim::Exact(3)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                             {{"o", 0, kFloat, {Dim::Exact(5)}}})
                   .IsOK());
  ShapeContract dynamic_exact = contract;
  EXPECT_FALSE(BindToWrapper(dynamic_exact, {{"b", 0, kFloat, {Dim::Unknown()}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                             {{"o", 0, kFloat, {Dim::Exact(6)}}})
                   .IsOK());

  ShapeContract other = contract;
  EXPECT_FALSE(BindToWrapper(other, {{"b", 0, kFloat, {Dim::Exact(4)}}, {"a", 1, kFloat, {Dim::Exact(2)}}},
                             {{"o", 0, kFloat, {Dim::Exact(6)}}})
                   .IsOK());
  ShapeContract missing = contract;
  EXPECT_FALSE(BindToWrapper(missing, {{"a", 1, kFloat, {Dim::Exact(2)}}}, {{"o", 0, kFloat, {Dim::Exact(6)}}})
                   .IsOK());
}

TEST(QnnUnit_ShapeContractTest, CompileSignatureKeepsUnresolvedDims) {
  const RuleRegistry registry = RuleRegistry::CreateDefault();
  const InferenceGraph graph = StaticChainGraph();
  InferenceContext ctx(registry);
  ASSERT_TRUE(ctx.Build(graph, {}, 0));
  CompileSignature unresolved = DeriveCompileSignature(graph, ctx);
  EXPECT_FALSE(unresolved.IsComplete());

  InferenceSeeds seeds;
  seeds.symbols["N"] = 2;
  ASSERT_TRUE(ctx.Build(graph, seeds, 0));
  CompileSignature s = DeriveCompileSignature(graph, ctx);
  ASSERT_TRUE(s.IsComplete());
  EXPECT_EQ(s.inputs[0].dims, std::vector<int64_t>({2, 3, 4}));
  EXPECT_EQ(s.inputs[0].symbols[0], "N");
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
