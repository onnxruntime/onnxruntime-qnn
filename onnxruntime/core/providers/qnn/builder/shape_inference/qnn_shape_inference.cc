// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"

#include <algorithm>
#include <limits>
#include <set>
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
  return kind == other.kind && value == other.value && symbol == other.symbol && upper_bound == other.upper_bound;
}

std::string Dim::ToString() const {
  switch (kind) {
    case Kind::kExact:
      return std::to_string(value);
    case Kind::kSymbolic:
      return symbol;
    case Kind::kCount:
      return symbol + (upper_bound ? "<=" + std::to_string(*upper_bound) : std::string{});
    case Kind::kUnknown:
    default:
      return upper_bound ? "?<=" + std::to_string(*upper_bound) : "?";
  }
}

bool TensorFact::HasExactShape() const {
  return rank_known && std::all_of(dims.begin(), dims.end(), [](const Dim& d) { return d.IsExact(); });
}

std::optional<std::vector<int64_t>> TensorFact::ExactShape() const {
  if (!HasExactShape()) {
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
    std::optional<int64_t> extent = d.IsExact() ? std::optional<int64_t>(d.value) : d.upper_bound;
    if (!extent) {
      return std::nullopt;
    }
    std::optional<int64_t> next = CheckedMul(total, *extent);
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

constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void HashBytes(uint64_t& h, const void* data, size_t size) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < size; ++i) {
    h ^= bytes[i];
    h *= kFnvPrime;
  }
}

void HashString(uint64_t& h, const std::string& s) {
  HashBytes(h, s.data(), s.size());
  const unsigned char sep = 0xFF;
  HashBytes(h, &sep, 1);
}

void HashInt(uint64_t& h, int64_t v) { HashBytes(h, &v, sizeof(v)); }

void HashFact(uint64_t& h, const TensorFact& fact) {
  HashInt(h, fact.dtype);
  HashInt(h, fact.declared_rank_known ? static_cast<int64_t>(fact.declared_dims.size()) : -1);
  for (int64_t d : fact.declared_dims) {
    HashInt(h, d);
  }
  for (const std::string& s : fact.declared_symbols) {
    HashString(h, s);
  }
}

void HashGraph(uint64_t& h, const InferenceGraph& graph) {
  HashString(h, graph.scope);
  for (const std::string& name : graph.input_names) {
    HashString(h, name);
  }
  for (const std::string& name : graph.output_names) {
    HashString(h, name);
  }
  for (const auto& [name, fact] : graph.declared) {
    HashString(h, name);
    HashFact(h, fact);
  }
  for (const InferenceInitializer& init : graph.initializers) {
    HashString(h, init.name);
    HashInt(h, init.immutable ? 1 : 0);
    HashFact(h, init.fact);
    if (init.int64_data) {
      for (int64_t v : *init.int64_data) {
        HashInt(h, v);
      }
    }
  }
  for (const InferenceNode& node : graph.nodes) {
    HashString(h, node.name);
    HashString(h, node.domain);
    HashString(h, node.op_type);
    HashInt(h, node.since_version);
    for (const std::string& name : node.inputs) {
      HashString(h, name);
    }
    for (const std::string& name : node.outputs) {
      HashString(h, name);
    }
    for (const auto& [attr_name, attr] : node.attributes) {
      HashString(h, attr_name);
      if (attr.i) {
        HashInt(h, *attr.i);
      }
      if (attr.ints) {
        for (int64_t v : *attr.ints) {
          HashInt(h, v);
        }
      }
      if (attr.s) {
        HashString(h, *attr.s);
      }
    }
    for (const auto& [attr_name, subgraph] : node.subgraphs) {
      HashString(h, attr_name);
      if (subgraph) {
        HashGraph(h, *subgraph);
      }
    }
  }
}

bool MergeDim(Dim& existing, const Dim& incoming, std::string& reason) {
  using Kind = Dim::Kind;
  auto merge_bound = [](std::optional<int64_t> a, std::optional<int64_t> b) -> std::optional<int64_t> {
    if (a && b) {
      return std::min(*a, *b);
    }
    return a ? a : b;
  };

  if (incoming.kind == Kind::kUnknown) {
    existing.upper_bound = existing.IsExact() ? std::nullopt : merge_bound(existing.upper_bound, incoming.upper_bound);
    return true;
  }
  if (existing.kind == Kind::kUnknown) {
    const std::optional<int64_t> bound = existing.upper_bound;
    existing = incoming;
    if (!existing.IsExact()) {
      existing.upper_bound = merge_bound(bound, incoming.upper_bound);
    }
    return true;
  }
  if (existing.IsExact() && incoming.IsExact()) {
    if (existing.value != incoming.value) {
      reason = "dimension " + existing.ToString() + " contradicts " + incoming.ToString();
      return false;
    }
    return true;
  }
  // P is not C: an exact declaration never absorbs a run-dependent count.
  if ((existing.kind == Kind::kCount && incoming.IsExact()) || (existing.IsExact() && incoming.kind == Kind::kCount)) {
    reason = "exact dimension contradicts run-dependent count " +
             (existing.kind == Kind::kCount ? existing.ToString() : incoming.ToString());
    return false;
  }
  if (existing.IsExact()) {
    return true;  // Exact refines a symbol.
  }
  if (incoming.IsExact()) {
    existing = incoming;
    return true;
  }
  if (incoming.kind == Kind::kCount && existing.kind == Kind::kSymbolic) {
    const std::optional<int64_t> bound = existing.upper_bound;
    existing = incoming;
    existing.upper_bound = merge_bound(bound, incoming.upper_bound);
    return true;
  }
  existing.upper_bound = merge_bound(existing.upper_bound, incoming.upper_bound);
  return true;
}

}  // namespace

uint64_t FingerprintGraph(const InferenceGraph& graph) {
  uint64_t h = kFnvOffset;
  HashGraph(h, graph);
  return h;
}

uint64_t FingerprintSeeds(const InferenceSeeds& seeds) {
  uint64_t h = kFnvOffset;
  for (const auto& [symbol, value] : seeds.symbols) {
    HashString(h, symbol);
    HashInt(h, value);
  }
  for (const auto& [name, dims] : seeds.per_input) {
    HashString(h, name);
    for (int64_t d : dims) {
      HashInt(h, d);
    }
  }
  return h;
}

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

  if (incoming.values) {
    if (existing.values) {
      if (existing.values->size() != incoming.values->size()) {
        reason = "shape/control value count contradicts";
        return false;
      }
      for (size_t i = 0; i < existing.values->size(); ++i) {
        std::string value_reason;
        if (!MergeDim((*existing.values)[i], (*incoming.values)[i], value_reason)) {
          reason = "value " + std::to_string(i) + ": " + value_reason;
          return false;
        }
      }
    } else {
      existing.values = incoming.values;
    }
    existing.values_immutable = existing.values_immutable || incoming.values_immutable;
  }

  if (incoming.padding.kind != Padding::Kind::kNone) {
    // Disagreeing tail facts are not a contradiction of the shape; only the weaker claim survives.
    existing.padding = existing.padding.kind == Padding::Kind::kNone || existing.padding == incoming.padding
                           ? incoming.padding
                           : Padding::Unspecified();
  }

  if (!existing.declared_rank_known && incoming.declared_rank_known) {
    existing.declared_rank_known = true;
    existing.declared_dims = incoming.declared_dims;
    existing.declared_symbols = incoming.declared_symbols;
  }
  if (existing.provenance == Provenance::kDeclaration) {
    existing.provenance = incoming.provenance;
  }
  return true;
}

//
// RuleContext
//

const TensorFact* RuleContext::Input(size_t index) const {
  if (index >= node_.inputs.size() || node_.inputs[index].empty()) {
    return nullptr;
  }
  return ctx_.Lookup(graph_, node_.inputs[index]);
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

void RuleContext::InferSubgraph(const std::string& attribute_name,
                                const std::vector<TensorFact>& subgraph_inputs,
                                std::vector<TensorFact>& subgraph_outputs) {
  auto it = node_.subgraphs.find(attribute_name);
  if (it == node_.subgraphs.end() || it->second == nullptr) {
    Diagnose(InferenceSeverity::kUnresolved, "missing subgraph '" + attribute_name + "'");
    return;
  }
  const InferenceGraph& sub = *it->second;
  ctx_.parent_scope_[sub.scope] = graph_.scope;

  for (size_t i = 0; i < sub.input_names.size(); ++i) {
    TensorFact fact;
    auto decl = sub.declared.find(sub.input_names[i]);
    if (decl != sub.declared.end()) {
      fact = decl->second;
    }
    if (i < subgraph_inputs.size()) {
      TensorFact merged = fact;
      std::string reason;
      if (MergeFacts(merged, subgraph_inputs[i], reason)) {
        fact = std::move(merged);
      } else {
        Diagnose(InferenceSeverity::kMismatch, "subgraph input " + sub.input_names[i] + ": " + reason);
      }
    }
    ctx_.SetFact({sub.scope, sub.input_names[i]}, fact, node_.name);
  }
  ctx_.InferGraph(sub);

  subgraph_outputs.clear();
  for (const std::string& out : sub.output_names) {
    const TensorFact* fact = ctx_.Lookup(sub, out);
    subgraph_outputs.push_back(fact ? *fact : TensorFact{});
  }
}

//
// Default rules. Each rule is pure: it reads facts and attributes only.
//

namespace {

std::vector<Dim> DimsToValues(const std::vector<Dim>& dims, int64_t start, int64_t end) {
  return std::vector<Dim>(dims.begin() + start, dims.begin() + end);
}

bool IdentityRule(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
  const TensorFact* in = ctx.Input(0);
  if (in != nullptr && !outputs.empty()) {
    TensorFact out = *in;
    out.provenance = Provenance::kRule;
    out.declared_rank_known = false;
    out.declared_dims.clear();
    out.declared_symbols.clear();
    outputs[0] = std::move(out);
  }
  return true;
}

bool CastRule(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
  const TensorFact* in = ctx.Input(0);
  std::optional<int64_t> to = ctx.GetInt("to");
  if (in == nullptr || !to || outputs.empty()) {
    return true;
  }
  TensorFact out;
  out.dtype = static_cast<int32_t>(*to);
  out.rank_known = in->rank_known;
  out.dims = in->dims;
  // Keep shape/control contents only when every value survives the conversion unchanged.
  const bool int_to_int = (in->dtype == kDtypeInt64 || in->dtype == kDtypeInt32) &&
                          (out.dtype == kDtypeInt64 || out.dtype == kDtypeInt32);
  auto representable = [&out](const Dim& v) {
    if (out.dtype == kDtypeInt64) {
      return true;
    }
    constexpr int64_t kMin = std::numeric_limits<int32_t>::min();
    constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
    if (v.IsExact()) {
      return v.value >= kMin && v.value <= kMax;
    }
    return v.upper_bound.has_value() && *v.upper_bound <= kMax;  // Non-exact values are non-negative extents.
  };
  if (int_to_int && in->values && std::all_of(in->values->begin(), in->values->end(), representable)) {
    out.values = in->values;
    out.values_immutable = in->values_immutable;
  }
  // A fill value survives only an integer conversion that represents it; otherwise the tail is unspecified.
  out.padding = in->padding;
  if (in->padding.kind == Padding::Kind::kFill &&
      !(int_to_int && representable(Dim::Exact(static_cast<int64_t>(in->padding.fill))))) {
    out.padding = Padding::Unspecified();
  }
  out.provenance = Provenance::kRule;
  outputs[0] = std::move(out);
  return true;
}

bool TransposeRule(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
  const TensorFact* in = ctx.Input(0);
  if (in == nullptr || !in->rank_known || outputs.empty()) {
    return true;
  }
  const size_t rank = in->dims.size();
  std::vector<int64_t> perm = ctx.GetInts("perm").value_or(std::vector<int64_t>{});
  if (perm.empty()) {
    for (size_t i = 0; i < rank; ++i) {
      perm.push_back(static_cast<int64_t>(rank - 1 - i));
    }
  }
  std::vector<bool> seen(rank, false);
  if (perm.size() != rank) {
    ctx.Diagnose(InferenceSeverity::kUnresolved, "perm size does not match input rank");
    return true;
  }
  TensorFact out;
  out.dtype = in->dtype;
  out.rank_known = true;
  for (int64_t p : perm) {
    if (p < 0 || static_cast<size_t>(p) >= rank || seen[static_cast<size_t>(p)]) {
      ctx.Diagnose(InferenceSeverity::kUnresolved, "perm is not a permutation");
      return true;
    }
    seen[static_cast<size_t>(p)] = true;
    out.dims.push_back(in->dims[static_cast<size_t>(p)]);
  }
  out.padding = in->padding;
  out.provenance = Provenance::kRule;
  outputs[0] = std::move(out);
  return true;
}

bool ShapeRule(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
  const TensorFact* in = ctx.Input(0);
  if (in == nullptr || !in->rank_known || outputs.empty()) {
    return true;
  }
  const int64_t rank = static_cast<int64_t>(in->dims.size());
  auto clamp = [rank](int64_t v) {
    if (v < 0) {
      v += rank;
    }
    return std::clamp<int64_t>(v, 0, rank);
  };
  const int64_t start = clamp(ctx.GetInt("start").value_or(0));
  const int64_t end = std::max(start, clamp(ctx.GetInt("end").value_or(rank)));

  TensorFact out;
  out.dtype = kDtypeInt64;
  out.rank_known = true;
  out.dims = {Dim::Exact(end - start)};
  // Contents are the input's logical dims, which may include a run-dependent count C.
  out.values = DimsToValues(in->dims, start, end);
  out.values_immutable = true;
  out.provenance = Provenance::kRule;
  outputs[0] = std::move(out);
  return true;
}

bool ReshapeRule(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
  const TensorFact* data = ctx.Input(0);
  const TensorFact* shape = ctx.Input(1);
  if (data == nullptr || shape == nullptr || outputs.empty()) {
    return true;
  }
  if (!shape->values || !shape->values_immutable) {
    ctx.Diagnose(InferenceSeverity::kUnresolved, "shape input contents are not proven");
    return true;
  }
  const bool allow_zero = ctx.GetInt("allowzero").value_or(0) != 0;

  TensorFact out;
  out.dtype = data->dtype;
  out.rank_known = true;
  std::optional<size_t> infer_axis;
  for (size_t i = 0; i < shape->values->size(); ++i) {
    const Dim& v = (*shape->values)[i];
    if (!v.IsExact()) {
      out.dims.push_back(v);
      continue;
    }
    if (v.value == 0 && !allow_zero) {
      if (!data->rank_known || i >= data->dims.size()) {
        ctx.Diagnose(InferenceSeverity::kUnresolved, "zero copies an axis outside the input rank");
        out.dims.push_back(Dim::Unknown());
      } else {
        out.dims.push_back(data->dims[i]);
      }
    } else if (v.value == -1) {
      if (infer_axis) {
        ctx.Diagnose(InferenceSeverity::kMismatch, "more than one -1 in shape");
        return false;
      }
      infer_axis = i;
      out.dims.push_back(Dim::Unknown());
    } else if (v.value < -1) {
      ctx.Diagnose(InferenceSeverity::kMismatch, "invalid shape value " + std::to_string(v.value));
      return false;
    } else {
      out.dims.push_back(Dim::Exact(v.value));
    }
  }

  std::optional<std::vector<int64_t>> in_shape = data->ExactShape();
  if (in_shape) {
    int64_t total = 1;
    for (int64_t d : *in_shape) {
      std::optional<int64_t> next = CheckedMul(total, d);
      if (!next) {
        ctx.Diagnose(InferenceSeverity::kUnresolved, "element count overflows int64");
        return true;
      }
      total = *next;
    }
    int64_t known = 1;
    bool all_known = true;
    for (size_t i = 0; i < out.dims.size(); ++i) {
      if (infer_axis && i == *infer_axis) {
        continue;
      }
      if (!out.dims[i].IsExact()) {
        all_known = false;
        break;
      }
      std::optional<int64_t> next = CheckedMul(known, out.dims[i].value);
      if (!next) {
        ctx.Diagnose(InferenceSeverity::kUnresolved, "element count overflows int64");
        return true;
      }
      known = *next;
    }
    if (all_known) {
      if (infer_axis) {
        if (known == 0 || total % known != 0) {
          ctx.Diagnose(InferenceSeverity::kMismatch, "cannot infer -1 axis from element count");
          return false;
        }
        out.dims[*infer_axis] = Dim::Exact(total / known);
      } else if (known != total) {
        ctx.Diagnose(InferenceSeverity::kMismatch, "element count " + std::to_string(total) +
                                                       " does not match target shape count " +
                                                       std::to_string(known));
        return false;
      }
    }
  }
  if (data->values) {
    out.values = data->values;  // Reshape preserves element order.
    out.values_immutable = data->values_immutable;
  }
  out.padding = data->padding;  // Padded elements move but keep their values.
  out.provenance = Provenance::kRule;
  outputs[0] = std::move(out);
  return true;
}

// NonZero: INT64 [rank, C]. C is a run-dependent count bounded by the input's element capacity P;
// it is exact only when the input contents are immutable and fully known.
bool NonZeroRule(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs) {
  const TensorFact* in = ctx.Input(0);
  if (in == nullptr || !in->rank_known || outputs.empty() || ctx.Node().outputs.empty()) {
    return true;
  }
  TensorFact out;
  out.dtype = kDtypeInt64;
  out.rank_known = true;
  out.dims = {Dim::Exact(static_cast<int64_t>(in->dims.size()))};
  const bool folded = in->values && in->values_immutable &&
                      std::all_of(in->values->begin(), in->values->end(), [](const Dim& v) { return v.IsExact(); });
  if (folded) {
    out.dims.push_back(Dim::Exact(std::count_if(in->values->begin(), in->values->end(),
                                                [](const Dim& v) { return v.value != 0; })));
  } else {
    const std::optional<int64_t> capacity = in->CapacityElementCount();
    if (!capacity) {
      ctx.Diagnose(InferenceSeverity::kUnresolved, "NonZero capacity is not proven");
    }
    // Keyed by the output name, which is unique within the graph (node names may be empty).
    out.dims.push_back(Dim::Count("nonzero:" + ctx.Node().outputs[0], capacity));
    out.padding = Padding::Fill(-1);  // QNN NonZero writes -1 to every unused index slot.
  }
  out.provenance = Provenance::kRule;
  outputs[0] = std::move(out);
  return true;
}

}  // namespace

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

RuleRegistry RuleRegistry::CreateDefault() {
  constexpr int kMaxOpset = std::numeric_limits<int>::max();
  RuleRegistry registry;
  registry.Register("", "Identity", 1, kMaxOpset, IdentityRule);
  registry.Register("", "Cast", 1, kMaxOpset, CastRule);
  registry.Register("", "Transpose", 1, kMaxOpset, TransposeRule);
  registry.Register("", "Shape", 1, kMaxOpset, ShapeRule);
  // Reshape-1 takes `shape` as an attribute; only the input form is handled.
  registry.Register("", "Reshape", 5, kMaxOpset, ReshapeRule);
  registry.Register("", "NonZero", 9, kMaxOpset, NonZeroRule);
  return registry;
}

//
// InferenceContext
//

void InferenceContext::Invalidate() {
  facts_.clear();
  parent_scope_.clear();
  diagnostics_.clear();
  identity_ = {};
  built_ = false;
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

const TensorFact* InferenceContext::Lookup(const InferenceGraph& graph, const std::string& name) const {
  std::string scope = graph.scope;
  while (true) {
    auto it = facts_.find({scope, name});
    if (it != facts_.end()) {
      return &it->second;
    }
    auto parent = parent_scope_.find(scope);
    if (parent == parent_scope_.end()) {
      return nullptr;
    }
    scope = parent->second;
  }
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
  snapshot.identity = identity_;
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
      std::vector<Dim> values;
      values.reserve(init.int64_data->size());
      for (int64_t v : *init.int64_data) {
        values.push_back(Dim::Exact(v));
      }
      fact.values = std::move(values);
      fact.values_immutable = true;
    }
  } else {
    // Overridable initializers are graph inputs: their contents are never folded.
    fact.provenance = Provenance::kOverridableInitializer;
    fact.values.reset();
    fact.values_immutable = false;
  }
}

// Names a subgraph reads from enclosing scopes (captures).
void CollectOuterReferences(const InferenceGraph& graph, std::set<std::string>& refs) {
  std::set<std::string> local(graph.input_names.begin(), graph.input_names.end());
  for (const InferenceInitializer& init : graph.initializers) {
    local.insert(init.name);
  }
  for (const InferenceNode& node : graph.nodes) {
    for (const std::string& out : node.outputs) {
      local.insert(out);
    }
  }
  for (const InferenceNode& node : graph.nodes) {
    for (const std::string& in : node.inputs) {
      if (!in.empty() && local.count(in) == 0) {
        refs.insert(in);
      }
    }
    for (const auto& [attr, sub] : node.subgraphs) {
      if (sub) {
        std::set<std::string> nested;
        CollectOuterReferences(*sub, nested);
        for (const std::string& name : nested) {
          if (local.count(name) == 0) {
            refs.insert(name);
          }
        }
      }
    }
  }
}

}  // namespace

void InferenceContext::InferGraph(const InferenceGraph& graph) {
  for (const InferenceInitializer& init : graph.initializers) {
    TensorFact fact;
    SeedInitializerFact(init, fact);
    SetFact({graph.scope, init.name}, fact, init.name);
  }

  // Dependency order (Kahn) over in-graph producers, including subgraph captures.
  std::unordered_map<std::string, size_t> producer;
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    for (const std::string& out : graph.nodes[i].outputs) {
      if (!out.empty()) {
        producer[out] = i;
      }
    }
  }
  std::vector<std::vector<size_t>> consumers(graph.nodes.size());
  std::vector<size_t> pending(graph.nodes.size(), 0);
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    std::set<std::string> deps(graph.nodes[i].inputs.begin(), graph.nodes[i].inputs.end());
    for (const auto& [attr, sub] : graph.nodes[i].subgraphs) {
      if (sub) {
        CollectOuterReferences(*sub, deps);
      }
    }
    std::set<size_t> producers;
    for (const std::string& name : deps) {
      auto it = producer.find(name);
      if (!name.empty() && it != producer.end() && it->second != i) {
        producers.insert(it->second);
      }
    }
    pending[i] = producers.size();
    for (size_t p : producers) {
      consumers[p].push_back(i);
    }
  }
  std::vector<size_t> ready;
  for (size_t i = graph.nodes.size(); i-- > 0;) {
    if (pending[i] == 0) {
      ready.push_back(i);
    }
  }

  size_t visited = 0;
  while (!ready.empty()) {
    const size_t idx = ready.back();
    ready.pop_back();
    ++visited;
    const InferenceNode& node = graph.nodes[idx];

    std::vector<std::optional<TensorFact>> inferred(node.outputs.size());
    const InferenceRule* rule = registry_.Find(node.domain, node.op_type, node.since_version);
    if (rule != nullptr) {
      RuleContext rule_ctx(*this, graph, node);
      if (!(*rule)(rule_ctx, inferred)) {
        AddDiagnostic(InferenceSeverity::kMismatch, node.name, node.op_type + " rule disagrees with the graph");
        inferred.assign(node.outputs.size(), std::nullopt);
      }
    }

    for (size_t o = 0; o < node.outputs.size(); ++o) {
      const std::string& out_name = node.outputs[o];
      if (out_name.empty()) {
        continue;
      }
      // Missing rules keep the declaration; nothing is fabricated.
      TensorFact fact;
      auto decl = graph.declared.find(out_name);
      if (decl != graph.declared.end()) {
        fact = decl->second;
      }
      if (inferred[o]) {
        TensorFact merged = fact;
        std::string reason;
        if (MergeFacts(merged, *inferred[o], reason)) {
          fact = std::move(merged);
        } else {
          AddDiagnostic(InferenceSeverity::kMismatch, node.name,
                        out_name + ": inferred " + inferred[o]->ShapeString() + " vs declared " +
                            fact.ShapeString() + ": " + reason);
        }
      }
      SetFact({graph.scope, out_name}, fact, node.name);
    }

    for (size_t c : consumers[idx]) {
      if (--pending[c] == 0) {
        ready.push_back(c);
      }
    }
  }
  if (visited != graph.nodes.size()) {
    AddDiagnostic(InferenceSeverity::kUnresolved, graph.scope, "graph has a cycle; remaining nodes unresolved");
  }
}

bool InferenceContext::Build(const InferenceGraph& graph, const InferenceSeeds& seeds,
                             uint64_t settings_fingerprint, const InferenceSnapshot* inherited) {
  Invalidate();
  root_scope_ = graph.scope;
  identity_.graph_fingerprint = FingerprintGraph(graph);
  identity_.seed_fingerprint = FingerprintSeeds(seeds);
  identity_.settings_fingerprint = settings_fingerprint;

  // Seed external inputs: declarations, then explicit symbol/per-input assignments.
  std::map<std::string, std::pair<int64_t, std::string>> symbol_values;  // symbol -> (value, first user)
  for (const auto& [symbol, value] : seeds.symbols) {
    symbol_values[symbol] = {value, "symbol seed"};
  }
  for (const std::string& input : graph.input_names) {
    TensorFact fact;
    auto decl = graph.declared.find(input);
    if (decl != graph.declared.end()) {
      fact = decl->second;
    }
    fact.provenance = Provenance::kGraphInput;

    auto assign = seeds.per_input.find(input);
    if (assign != seeds.per_input.end()) {
      if (fact.rank_known && fact.dims.size() != assign->second.size()) {
        AddDiagnostic(InferenceSeverity::kConflict, input, "assigned rank contradicts declared rank");
        continue;
      }
      if (!fact.rank_known) {
        fact.rank_known = true;
        fact.dims.assign(assign->second.size(), Dim::Unknown());
      }
      for (size_t i = 0; i < assign->second.size(); ++i) {
        const int64_t v = assign->second[i];
        Dim& d = fact.dims[i];
        if (v < 0) {
          AddDiagnostic(InferenceSeverity::kConflict, input, "assigned dimension is negative");
        } else if (d.IsExact() && d.value != v) {
          AddDiagnostic(InferenceSeverity::kConflict, input,
                        "axis " + std::to_string(i) + " assigned " + std::to_string(v) +
                            " contradicts static " + std::to_string(d.value));
        } else if (d.kind == Dim::Kind::kSymbolic) {
          auto [it, inserted] = symbol_values.emplace(d.symbol, std::make_pair(v, input));
          if (!inserted && it->second.first != v) {
            AddDiagnostic(InferenceSeverity::kConflict, input,
                          "symbol " + d.symbol + " assigned " + std::to_string(v) + " contradicts " +
                              std::to_string(it->second.first) + " from " + it->second.second);
          }
          d = Dim::Exact(v);
        } else {
          d = Dim::Exact(v);
        }
      }
    }
    SetFact({graph.scope, input}, fact, input);
  }

  // Apply symbol values uniformly so repeated symbols stay consistent.
  for (const std::string& input : graph.input_names) {
    auto it = facts_.find({graph.scope, input});
    if (it == facts_.end()) {
      continue;
    }
    for (Dim& d : it->second.dims) {
      if (d.kind == Dim::Kind::kSymbolic) {
        auto sym = symbol_values.find(d.symbol);
        if (sym != symbol_values.end()) {
          d = Dim::Exact(sym->second.first);
        }
      }
    }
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
      const bool adds_bound = std::any_of(merged.dims.begin(), merged.dims.end(), [](const Dim& d) {
        return !d.IsExact() && (d.kind == Dim::Kind::kCount || d.upper_bound.has_value());
      });
      if (adds_bound) {
        merged.provenance = Provenance::kInherited;
      }
      it->second = std::move(merged);
    }
  }

  InferGraph(graph);
  built_ = true;
  return !has_conflict_;
}

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
