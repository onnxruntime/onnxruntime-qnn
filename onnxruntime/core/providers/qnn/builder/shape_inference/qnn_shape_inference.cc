// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"

#include <algorithm>
#include <limits>
#include <sstream>

namespace onnxruntime {
namespace qnn {
namespace shape {

std::optional<int64_t> CheckedMul(int64_t a, int64_t b) {
  if (a == 0 || b == 0) {
    return 0;
  }
  if (a < 0 || b < 0) {
    return std::nullopt;  // Dimensions and capacities are non-negative.
  }
  if (a > std::numeric_limits<int64_t>::max() / b) {
    return std::nullopt;
  }
  return a * b;
}

bool Dim::operator==(const Dim& other) const {
  return kind == other.kind && value == other.value && (kind != Kind::kSymbolic || symbol == other.symbol);
}

std::string Dim::ToString() const {
  switch (kind) {
    case Kind::kExact:
      return std::to_string(value);
    case Kind::kSymbolic:
      return symbol;
    case Kind::kCapacity:
      return "P=" + std::to_string(value);
    case Kind::kUnknown:
    default:
      return "?";
  }
}

bool TensorFact::HasExactShape() const {
  return rank_known && std::all_of(dims.begin(), dims.end(), [](const Dim& d) { return d.IsExact() && d.IsFixed(); });
}

std::optional<std::vector<int64_t>> TensorFact::ExactShape() const {
  if (!HasExactShape()) {
    return std::nullopt;
  }
  return CompileShape();
}

bool TensorFact::HasFixedShape() const {
  return rank_known && std::all_of(dims.begin(), dims.end(), [](const Dim& d) { return d.IsFixed(); });
}

bool TensorFact::HasCapacityDims() const {
  return std::any_of(dims.begin(), dims.end(), [](const Dim& d) { return d.IsCapacity(); });
}

std::optional<std::vector<int64_t>> TensorFact::CompileShape() const {
  if (!HasFixedShape()) {
    return std::nullopt;
  }
  std::vector<int64_t> shape;
  shape.reserve(dims.size());
  for (const Dim& d : dims) {
    shape.push_back(d.value);
  }
  return shape;
}

std::optional<int64_t> TensorFact::CapacityElementCount() const {
  if (!rank_known) {
    return std::nullopt;
  }
  int64_t total = 1;
  for (const Dim& d : dims) {
    if (!d.IsFixed()) {
      return std::nullopt;
    }
    std::optional<int64_t> next = CheckedMul(total, d.value);
    if (!next) {
      return std::nullopt;
    }
    total = *next;
  }
  return total;
}

std::string TensorFact::ShapeString() const {
  if (!rank_known) {
    return "[unknown rank]";
  }
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    oss << (i ? "," : "") << dims[i].ToString();
  }
  oss << "]";
  return oss.str();
}

namespace {

bool MergeDim(Dim& existing, const Dim& incoming, std::string& reason) {
  using Kind = Dim::Kind;
  if (incoming.kind == Kind::kUnknown) {
    return true;
  }
  if (existing.kind == Kind::kUnknown) {
    existing = incoming;
    return true;
  }
  if ((existing.IsExact() || existing.IsCapacity()) && (incoming.IsExact() || incoming.IsCapacity())) {
    if (existing.value != incoming.value) {
      reason = "dimension " + existing.ToString() + " contradicts " + incoming.ToString();
      return false;
    }
    if (incoming.IsCapacity()) {
      existing.kind = Kind::kCapacity;
    }
    return true;
  }
  if (existing.IsExact() || existing.IsCapacity()) {
    return true;  // Exact refines a symbol.
  }
  if (incoming.IsExact() || incoming.IsCapacity()) {
    const std::string symbol = existing.symbol;
    existing = incoming;
    existing.symbol = symbol;
    return true;
  }
  return true;
}

}  // namespace

bool MergeFacts(TensorFact& existing, const TensorFact& incoming, std::string& reason) {
  if (incoming.dtype != kDtypeUndefined) {
    if (existing.dtype != kDtypeUndefined && existing.dtype != incoming.dtype) {
      reason = "dtype " + std::to_string(existing.dtype) + " contradicts " + std::to_string(incoming.dtype);
      return false;
    }
    existing.dtype = incoming.dtype;
  }

  if (incoming.rank_known) {
    if (!existing.rank_known) {
      existing.rank_known = true;
      existing.dims = incoming.dims;
    } else {
      if (existing.dims.size() != incoming.dims.size()) {
        reason = "rank " + std::to_string(existing.dims.size()) + " contradicts " +
                 std::to_string(incoming.dims.size());
        return false;
      }
      for (size_t i = 0; i < existing.dims.size(); ++i) {
        std::string dim_reason;
        if (!MergeDim(existing.dims[i], incoming.dims[i], dim_reason)) {
          reason = "axis " + std::to_string(i) + ": " + dim_reason;
          return false;
        }
      }
    }
  }

  if (incoming.compile_values) {
    if (existing.compile_values && *existing.compile_values != *incoming.compile_values) {
      reason = "compile-known shape/control values contradict";
      return false;
    }
    existing.compile_values = incoming.compile_values;
  }

  if (incoming.padding.kind != Padding::Kind::kNone) {
    // Disagreeing tail facts are not a contradiction of the shape; only the weaker claim survives.
    existing.padding = incoming.padding.kind == Padding::Kind::kUnresolved ||
                               existing.padding.kind == Padding::Kind::kNone ||
                               existing.padding.kind == Padding::Kind::kUnresolved || existing.padding == incoming.padding
                           ? incoming.padding
                           : Padding::Unspecified();
  }

  if (existing.provenance == Provenance::kDeclaration) {
    existing.provenance = incoming.provenance;
  }
  return true;
}

// RuleContext

const TensorFact* RuleContext::Input(size_t index) const {
  if (index >= node_.inputs.size() || node_.inputs[index].empty()) {
    return nullptr;
  }
  return ctx_.GetFact({graph_.scope, node_.inputs[index]});
}

std::optional<int64_t> RuleContext::GetInt(const std::string& name) const {
  auto it = node_.attributes.find(name);
  return it == node_.attributes.end() ? std::nullopt : it->second.i;
}

std::optional<std::vector<int64_t>> RuleContext::GetInts(const std::string& name) const {
  auto it = node_.attributes.find(name);
  return it == node_.attributes.end() ? std::nullopt : it->second.ints;
}

void RuleContext::Diagnose(InferenceSeverity severity, const std::string& message) {
  ctx_.AddDiagnostic(severity, node_.name, node_.op_type + ": " + message);
}

void RuleRegistry::Register(const std::string& domain, const std::string& op_type, int since_min, int since_max,
                            InferenceRule rule) {
  rules_[{domain, op_type}].push_back(Entry{since_min, since_max, std::move(rule)});
}

const InferenceRule* RuleRegistry::Find(const std::string& domain, const std::string& op_type,
                                        int since_version) const {
  const std::string normalized = domain == "ai.onnx" ? std::string{} : domain;
  auto it = rules_.find({normalized, op_type});
  if (it == rules_.end()) {
    return nullptr;
  }
  for (const Entry& entry : it->second) {
    if (since_version >= entry.since_min && since_version <= entry.since_max) {
      return &entry.rule;
    }
  }
  return nullptr;
}

// InferenceContext

void InferenceContext::Invalidate() {
  facts_.clear();
  diagnostics_.clear();
  has_conflict_ = false;
}

void InferenceContext::AddDiagnostic(InferenceSeverity severity, std::string value_or_node, std::string message) {
  if (severity == InferenceSeverity::kConflict) {
    has_conflict_ = true;
  }
  diagnostics_.push_back({severity, std::move(value_or_node), std::move(message)});
}

std::string InferenceContext::ConflictSummary() const {
  std::string summary;
  for (const InferenceDiagnostic& diag : diagnostics_) {
    if (diag.severity == InferenceSeverity::kConflict) {
      summary += (summary.empty() ? "" : "; ") + diag.value_or_node + ": " + diag.message;
    }
  }
  return summary;
}

const TensorFact* InferenceContext::GetFact(const std::string& name) const {
  return GetFact(ValueId{root_scope_, name});
}

const TensorFact* InferenceContext::GetFact(const ValueId& id) const {
  auto it = facts_.find(id);
  return it == facts_.end() ? nullptr : &it->second;
}

void InferenceContext::SetFact(const ValueId& id, const TensorFact& fact, const std::string& origin) {
  auto it = facts_.find(id);
  if (it == facts_.end()) {
    facts_.emplace(id, fact);
    return;
  }
  TensorFact merged = it->second;
  std::string reason;
  if (!MergeFacts(merged, fact, reason)) {
    AddDiagnostic(InferenceSeverity::kMismatch, origin, id.ToString() + ": " + reason);
    return;  // Keep the existing fact.
  }
  it->second = std::move(merged);
}

InferenceSnapshot InferenceContext::Snapshot() const {
  InferenceSnapshot snapshot;
  snapshot.facts = facts_;
  return snapshot;
}

namespace {

void SeedInitializerFact(const InferenceInitializer& init, TensorFact& fact) {
  fact = init.fact;
  if (init.immutable) {
    fact.provenance = Provenance::kImmutableInitializer;
    constexpr size_t kMaxFoldedValues = 64;
    if (init.int64_data && init.int64_data->size() <= kMaxFoldedValues && fact.rank_known && fact.dims.size() <= 1) {
      fact.compile_values = init.int64_data;
    }
  } else {
    // Overridable initializers are graph inputs: their contents are never folded.
    fact.provenance = Provenance::kOverridableInitializer;
    fact.compile_values.reset();
  }
}

}  // namespace

void InferenceContext::InferGraph(const InferenceGraph& graph) {
  for (const InferenceInitializer& init : graph.initializers) {
    TensorFact fact;
    SeedInitializerFact(init, fact);
    // A newly overridable initializer invalidates any inherited compile-known contents.
    auto existing = facts_.find({graph.scope, init.name});
    if (!init.immutable && existing != facts_.end()) {
      existing->second.compile_values.reset();
    }
    SetFact({graph.scope, init.name}, fact, init.name);
  }

  // BuildGraph preserves Graph_GetNodes' producer-before-consumer ordering.
  for (const InferenceNode& node : graph.nodes) {
    std::vector<std::optional<TensorFact>> inferred(node.outputs.size());
    const bool capacity_input = std::any_of(node.inputs.begin(), node.inputs.end(), [&](const std::string& name) {
      const TensorFact* input = GetFact({graph.scope, name});
      return input != nullptr && (input->HasCapacityDims() || input->padding.kind != Padding::Kind::kNone);
    });
    // Ordinary missing shapes use the standard service, even when a supplement is registered.
    bool needs_standard = capacity_input;
    for (const std::string& output : node.outputs) {
      if (output.empty()) {
        continue;
      }
      auto decl = graph.declared.find(output);
      if (decl == graph.declared.end() || !decl->second.HasExactShape() ||
          decl->second.dtype == kDtypeUndefined) {
        needs_standard = true;
        break;
      }
    }
    if (needs_standard && standard_inference_) {
      std::vector<std::optional<TensorFact>> inputs;
      for (const std::string& name : node.inputs) {
        const TensorFact* input = name.empty() ? nullptr : GetFact({graph.scope, name});
        inputs.push_back(input ? std::optional<TensorFact>(*input) : std::nullopt);
      }
      std::vector<int32_t> output_dtypes;
      for (const std::string& name : node.outputs) {
        auto decl = graph.declared.find(name);
        output_dtypes.push_back(decl != graph.declared.end() ? decl->second.dtype : kDtypeUndefined);
      }
      std::string diagnostic;
      if (!standard_inference_(node, inputs, output_dtypes, inferred, diagnostic)) {
        inferred.assign(node.outputs.size(), std::nullopt);
        AddDiagnostic(InferenceSeverity::kUnresolved, node.name, std::move(diagnostic));
      }
    }

    std::vector<std::optional<TensorFact>> supplements(node.outputs.size());
    const InferenceRule* rule = registry_.Find(node.domain, node.op_type, node.since_version);
    if (rule != nullptr) {
      RuleContext rule_ctx(*this, graph, node);
      if (!(*rule)(rule_ctx, supplements)) {
        AddDiagnostic(InferenceSeverity::kMismatch, node.name, node.op_type + " rule disagrees with the graph");
        supplements.assign(node.outputs.size(), std::nullopt);
      }
    }

    for (size_t o = 0; o < node.outputs.size(); ++o) {
      const std::string& out_name = node.outputs[o];
      if (out_name.empty()) {
        continue;
      }
      // Preserve declarations and merge only compatible standard and supplementary facts.
      TensorFact fact;
      auto decl = graph.declared.find(out_name);
      if (decl != graph.declared.end()) {
        fact = decl->second;
      }
      // Numeric inference does not prove a capacity consumer's execution semantics.
      // A qualified supplement must resolve this marker before capability/composition.
      if (capacity_input) {
        fact.padding = Padding::Unresolved();
      }
      for (const auto* candidate : {&inferred[o], &supplements[o]}) {
        if (!*candidate) {
          continue;
        }
        TensorFact merged = fact;
        std::string reason;
        if (MergeFacts(merged, **candidate, reason)) {
          if (candidate == &supplements[o] && (*candidate)->HasFixedShape() &&
              (*candidate)->padding.kind == Padding::Kind::kNone) {
            merged.padding = Padding{};  // A complete supplement qualifies a non-padded result.
          }
          fact = std::move(merged);
        } else {
          AddDiagnostic(InferenceSeverity::kMismatch, node.name,
                        out_name + ": inferred " + (*candidate)->ShapeString() + " vs existing " +
                            fact.ShapeString() + ": " + reason);
        }
      }
      SetFact({graph.scope, out_name}, fact, node.name);
    }
  }
}

bool InferenceContext::Build(const InferenceGraph& graph, const InferenceSnapshot* inherited) {
  Invalidate();
  root_scope_ = graph.scope;

  // Input declarations already reflect Core's specialization.
  for (const std::string& input : graph.input_names) {
    TensorFact fact;
    auto decl = graph.declared.find(input);
    if (decl != graph.declared.end()) {
      fact = decl->second;
    }
    fact.provenance = Provenance::kGraphInput;
    SetFact({graph.scope, input}, fact, input);
  }

  // Partition handoff: import validated inherited facts for this view's external inputs.
  if (inherited != nullptr) {
    for (const std::string& input : graph.input_names) {
      const TensorFact* parent = inherited->Find({graph.scope, input});
      if (parent == nullptr) {
        continue;
      }
      auto it = facts_.find({graph.scope, input});
      if (it == facts_.end()) {
        continue;
      }
      TensorFact merged = it->second;
      std::string reason;
      if (!MergeFacts(merged, *parent, reason)) {
        AddDiagnostic(InferenceSeverity::kConflict, input, "inherited fact contradicts partition view: " + reason);
        continue;
      }
      if (merged.HasCapacityDims()) {
        merged.provenance = Provenance::kInherited;
      }
      it->second = std::move(merged);
    }
  }

  InferGraph(graph);
  return !has_conflict_;
}

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
