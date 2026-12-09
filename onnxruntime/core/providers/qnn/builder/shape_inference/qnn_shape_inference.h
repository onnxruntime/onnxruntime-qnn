// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// EP-local compile-time shape inference for dynamic input shapes.
//
// This file intentionally does NOT include ort_api.h: it holds only owned data and pure rules, so
// no callback-scoped ORT handle can leak into inference results. See qnn_shape_ort_adapter.h.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onnxruntime {
namespace qnn {
namespace shape {

// ONNX TensorProto element type values; kept numeric to avoid an ORT/ONNX header dependency.
constexpr int32_t kDtypeUndefined = 0;
constexpr int32_t kDtypeInt32 = 6;
constexpr int32_t kDtypeInt64 = 7;

std::optional<int64_t> CheckedMul(int64_t a, int64_t b);

// One logical dimension. Capacity (upper_bound) is a separate proven fact, never the dimension value.
struct Dim {
  enum class Kind : uint8_t {
    kUnknown,   // Nothing proven.
    kExact,     // Compile-known value.
    kSymbolic,  // Named symbol not specialized by S.
    kCount,     // Run-dependent count C identified by `symbol`, with 0 <= C <= upper_bound when bounded.
  };

  Kind kind = Kind::kUnknown;
  int64_t value = 0;
  std::string symbol;
  std::optional<int64_t> upper_bound;

  static Dim Unknown() { return Dim{}; }
  static Dim Exact(int64_t v) { return Dim{Kind::kExact, v, {}, std::nullopt}; }
  static Dim Symbolic(std::string name) { return Dim{Kind::kSymbolic, 0, std::move(name), std::nullopt}; }
  static Dim Count(std::string id, std::optional<int64_t> bound) {
    return Dim{Kind::kCount, 0, std::move(id), bound};
  }

  bool IsExact() const { return kind == Kind::kExact; }
  bool operator==(const Dim& other) const;
  bool operator!=(const Dim& other) const { return !(*this == other); }
  std::string ToString() const;
};

enum class Provenance : uint8_t {
  kDeclaration,  // Original ONNX/ORT value info.
  kGraphInput,   // External graph input (part of S).
  kImmutableInitializer,
  kOverridableInitializer,
  kRule,       // Produced by a registered inference rule.
  kInherited,  // Imported from a validated full-graph snapshot during partition handoff.
};

// Contents of the padded region of a capacity-backed tensor (elements beyond the run-dependent count).
struct Padding {
  enum class Kind : uint8_t {
    kNone,         // No padded region.
    kFill,         // Every padded element equals `fill`.
    kUnspecified,  // Padded elements hold unspecified values and must not be read.
  };

  Kind kind = Kind::kNone;
  double fill = 0;

  static Padding Fill(double value) { return Padding{Kind::kFill, value}; }
  static Padding Unspecified() { return Padding{Kind::kUnspecified, 0}; }
  bool operator==(const Padding& other) const {
    return kind == other.kind && (kind != Kind::kFill || fill == other.fill);
  }
  bool operator!=(const Padding& other) const { return !(*this == other); }
};

// Logical facts for one value. Original declarations are kept beside inferred dimensions.
struct TensorFact {
  int32_t dtype = kDtypeUndefined;
  bool rank_known = false;
  std::vector<Dim> dims;
  // Original declaration (-1 for non-static) and symbol names, never rewritten.
  std::vector<int64_t> declared_dims;
  std::vector<std::string> declared_symbols;
  bool declared_rank_known = false;
  // Contents of shape/control tensors (for example Shape outputs). Distinct from `dims`.
  std::optional<std::vector<Dim>> values;
  // True only when `values` are proven immutable or S-dependent (never sample data).
  bool values_immutable = false;
  // Tail semantics when a dim is a run-dependent count stored at its capacity.
  Padding padding;
  Provenance provenance = Provenance::kDeclaration;

  bool HasExactShape() const;
  std::optional<std::vector<int64_t>> ExactShape() const;
  // Product of exact dims or count upper bounds; nullopt if any dim is unbounded or on overflow.
  std::optional<int64_t> CapacityElementCount() const;
  std::string ShapeString() const;
};

// Graph-scoped value identity. Raw names alone are insufficient across nested graphs.
struct ValueId {
  std::string scope;
  std::string name;

  bool operator==(const ValueId& other) const { return scope == other.scope && name == other.name; }
  bool operator<(const ValueId& other) const {
    return scope != other.scope ? scope < other.scope : name < other.name;
  }
  std::string ToString() const { return scope + "::" + name; }
};

struct AttributeValue {
  std::optional<int64_t> i;
  std::optional<std::vector<int64_t>> ints;
  std::optional<std::string> s;
};

struct InferenceGraph;

struct InferenceNode {
  std::string name;
  std::string domain;
  std::string op_type;
  int since_version = 0;
  std::vector<std::string> inputs;   // Empty string means an omitted optional input.
  std::vector<std::string> outputs;  // Empty string means an omitted optional output.
  std::map<std::string, AttributeValue> attributes;
  // Nested graphs keyed by attribute name; they resolve outer names through the scope chain.
  std::map<std::string, std::shared_ptr<InferenceGraph>> subgraphs;
};

struct InferenceInitializer {
  std::string name;
  TensorFact fact;
  // Constant initializers may be folded; overridable ones (also graph inputs) must not be.
  bool immutable = false;
  std::optional<std::vector<int64_t>> int64_data;  // Small integer data only.
};

// Owned, handle-free description of one graph view used by inference.
struct InferenceGraph {
  std::string scope;
  std::vector<std::string> input_names;  // Non-initializer graph inputs, declaration order.
  std::vector<std::string> output_names;
  std::map<std::string, TensorFact> declared;  // Declared value info for inputs/outputs/intermediates.
  std::vector<InferenceInitializer> initializers;
  std::vector<InferenceNode> nodes;
};

enum class InferenceSeverity : uint8_t {
  kInfo,
  kUnresolved,  // A fact could not be proven; left unknown.
  kMismatch,    // A rule disagrees with the graph; the declaration is kept and nothing is refined.
  kConflict,    // Contradiction with explicit seeds or inherited facts; fatal for initialization.
};

struct InferenceDiagnostic {
  InferenceSeverity severity = InferenceSeverity::kInfo;
  std::string value_or_node;
  std::string message;
};

// Explicit named-symbol seeds. Must agree with static declarations.
using SymbolBindings = std::map<std::string, int64_t>;
// Internal per-input assignment adapter; there is no public entry point for it yet.
using PerInputAssignments = std::map<std::string, std::vector<int64_t>>;

struct InferenceSeeds {
  SymbolBindings symbols;
  PerInputAssignments per_input;
};

// Identity of everything an inference result depends on; used for reuse/invalidation.
struct ContextIdentity {
  uint64_t graph_fingerprint = 0;
  uint64_t seed_fingerprint = 0;
  uint64_t settings_fingerprint = 0;

  bool operator==(const ContextIdentity& other) const {
    return graph_fingerprint == other.graph_fingerprint && seed_fingerprint == other.seed_fingerprint &&
           settings_fingerprint == other.settings_fingerprint;
  }
  bool operator!=(const ContextIdentity& other) const { return !(*this == other); }
};

uint64_t FingerprintGraph(const InferenceGraph& graph);
uint64_t FingerprintSeeds(const InferenceSeeds& seeds);

// Merges `incoming` into `existing`; returns false (with a reason) on contradiction.
bool MergeFacts(TensorFact& existing, const TensorFact& incoming, std::string& reason);

class InferenceContext;

// Read-only view handed to rules. Rules must not create QNN nodes or execute operators.
class RuleContext {
 public:
  RuleContext(InferenceContext& ctx, const InferenceGraph& graph, const InferenceNode& node)
      : ctx_(ctx), graph_(graph), node_(node) {}

  const InferenceNode& Node() const { return node_; }
  const TensorFact* Input(size_t index) const;
  size_t NumInputs() const { return node_.inputs.size(); }
  std::optional<int64_t> GetInt(const std::string& name) const;
  std::optional<std::vector<int64_t>> GetInts(const std::string& name) const;
  // Runs inference over a nested graph with explicit input facts; captured outer values resolve
  // through the scope chain. Fills output facts in subgraph output order.
  void InferSubgraph(const std::string& attribute_name,
                     const std::vector<TensorFact>& subgraph_inputs,
                     std::vector<TensorFact>& subgraph_outputs);
  void Diagnose(InferenceSeverity severity, const std::string& message);

 private:
  InferenceContext& ctx_;
  const InferenceGraph& graph_;
  const InferenceNode& node_;
};

// A rule fills output facts or leaves them unset (unresolved). Returning false reports a mismatch:
// its outputs are discarded and the declarations are kept.
using InferenceRule = std::function<bool(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs)>;

class RuleRegistry {
 public:
  // Registers a rule for [since_min, since_max] of domain/op_type ("" is the ONNX domain).
  void Register(const std::string& domain, const std::string& op_type, int since_min, int since_max,
                InferenceRule rule);
  const InferenceRule* Find(const std::string& domain, const std::string& op_type, int since_version) const;

  // Identity, Cast, Transpose, Shape and exact Reshape.
  static RuleRegistry CreateDefault();

 private:
  struct Entry {
    int since_min;
    int since_max;
    InferenceRule rule;
  };
  std::map<std::pair<std::string, std::string>, std::vector<Entry>> rules_;
};

// Owned snapshot of logical facts; holds no graph handles and survives compile-context destruction.
struct InferenceSnapshot {
  ContextIdentity identity;
  std::map<ValueId, TensorFact> facts;

  const TensorFact* Find(const ValueId& id) const {
    auto it = facts.find(id);
    return it == facts.end() ? nullptr : &it->second;
  }
};

class InferenceContext {
 public:
  explicit InferenceContext(const RuleRegistry& registry) : registry_(registry) {}

  // Builds facts for `graph` with `seeds`. Inherited facts (partition handoff) are merged into the
  // matching graph inputs before propagation. Returns false only when explicit seeds or inherited
  // facts are contradicted; disagreements inside the graph are kMismatch diagnostics.
  bool Build(const InferenceGraph& graph, const InferenceSeeds& seeds, uint64_t settings_fingerprint,
             const InferenceSnapshot* inherited = nullptr);

  // True when this context was built for exactly `identity` and can be reused unchanged.
  bool IsValidFor(const ContextIdentity& identity) const { return built_ && identity_ == identity; }
  void Invalidate();

  const ContextIdentity& Identity() const { return identity_; }
  bool HasConflict() const { return has_conflict_; }
  const std::vector<InferenceDiagnostic>& Diagnostics() const { return diagnostics_; }
  std::string ConflictSummary() const;

  // Logical query; never returns capacity in place of a logical dimension.
  const TensorFact* GetFact(const std::string& name) const;
  const TensorFact* GetFact(const ValueId& id) const;
  const std::string& Scope() const { return root_scope_; }

  InferenceSnapshot Snapshot() const;

 private:
  friend class RuleContext;

  void InferGraph(const InferenceGraph& graph);
  const TensorFact* Lookup(const InferenceGraph& graph, const std::string& name) const;
  void SetFact(const ValueId& id, const TensorFact& fact, const std::string& origin);
  void AddDiagnostic(InferenceSeverity severity, std::string value_or_node, std::string message);

  const RuleRegistry& registry_;
  std::map<ValueId, TensorFact> facts_;
  // Scope chain: child scope -> parent scope, for captured outer values.
  std::map<std::string, std::string> parent_scope_;
  std::vector<InferenceDiagnostic> diagnostics_;
  std::string root_scope_;
  ContextIdentity identity_;
  bool built_ = false;
  bool has_conflict_ = false;
};

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
