// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/shape_inference/qnn_shape_contract.h"

#include <algorithm>
#include <limits>
#include <set>
#include <utility>

#include "nlohmann/json.hpp"

namespace onnxruntime {
namespace qnn {
namespace shape {

namespace {
constexpr const char* kSchemaName = "qnn.shape_contract";

ContractStatus ContractError(std::string message) {
  return ContractStatus::Error(ContractErrorCategory::kContract, std::move(message));
}

ContractStatus ArtifactError(std::string message) {
  return ContractStatus::Error(ContractErrorCategory::kArtifact, std::move(message));
}

std::string DescribeBinding(const PhysicalBinding& b) {
  std::string dims;
  for (size_t i = 0; i < b.dims.size(); ++i) {
    dims += (i ? "," : "") + std::to_string(b.dims[i]);
  }
  return std::string(b.is_input ? "input " : "output ") + b.name + " dtype=" + std::to_string(b.qnn_dtype) +
         " dims=[" + dims + "]";
}

std::string ShapeToString(gsl::span<const int64_t> shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    s += (i ? "," : "") + std::to_string(shape[i]);
  }
  return s + "]";
}
}  // namespace

const char* ContractErrorCategoryName(ContractErrorCategory category) {
  switch (category) {
    case ContractErrorCategory::kNone:
      return "ok";
    case ContractErrorCategory::kContract:
      return "contract";
    case ContractErrorCategory::kArtifact:
      return "artifact";
    case ContractErrorCategory::kCapacity:
      return "capacity";
    case ContractErrorCategory::kBinding:
      return "binding";
  }
  return "unknown";
}

std::string ContractStatus::ToString() const {
  return IsOK() ? "ok" : std::string("[shape ") + ContractErrorCategoryName(category) + "] " + message;
}

CompileSignature DeriveCompileSignature(const InferenceGraph& graph, const InferenceContext& ctx) {
  CompileSignature signature;
  for (const std::string& name : graph.input_names) {
    SignatureEntry entry;
    entry.name = name;
    entry.rank_known = false;
    if (const TensorFact* fact = ctx.GetFact(name)) {
      entry.rank_known = fact->rank_known;
      entry.dtype = fact->dtype;
      for (const Dim& d : fact->dims) {
        entry.dims.push_back(d.IsFixed() ? d.value : -1);
        entry.symbols.push_back(d.symbol);
      }
    }
    signature.inputs.push_back(std::move(entry));
  }
  return signature;
}

namespace {
bool IsCapacity(const Dim& d) { return d.IsCapacity(); }

// Exact value or capacity; -1 when the dim has neither.
int64_t FixedExtent(const Dim& d) {
  return d.IsFixed() ? d.value : -1;
}

ContractStatus ValidateIo(const IoContract& io, const char* kind) {
  if (!io.rank_known) {
    return ContractError(std::string(kind) + " " + io.name + " has no proven rank");
  }
  const bool padded = std::any_of(io.dims.begin(), io.dims.end(), IsCapacity);
  if (io.padding.kind == Padding::Kind::kUnresolved) {
    return ContractStatus::Error(ContractErrorCategory::kCapacity,
                                 std::string(kind) + " " + io.name + " has unqualified capacity/padding behavior");
  }
  if (padded && io.padding.kind == Padding::Kind::kNone) {
    return ContractError(std::string(kind) + " " + io.name +
                         " has a capacity dim but no padding semantics");
  }
  for (size_t a = 0; a < io.dims.size(); ++a) {
    if (FixedExtent(io.dims[a]) < 0) {
      const std::string where = std::string(kind) + " " + io.name + " axis " + std::to_string(a) + " (" +
                                io.dims[a].ToString() + ")";
      if (io.dims[a].IsCapacity()) {
        return ContractStatus::Error(ContractErrorCategory::kCapacity, where + " has no proven capacity");
      }
      return ContractError(where + " has no exact value or proven capacity");
    }
    if (io.dims[a].value > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      return ContractError(std::string(kind) + " " + io.name + " axis " + std::to_string(a) +
                           " exceeds the QNN dimension range");
    }
  }
  int64_t elements = 1;
  const bool empty = std::any_of(io.dims.begin(), io.dims.end(), [](const Dim& dim) { return dim.value == 0; });
  for (const Dim& dim : io.dims) {
    const auto product = CheckedMul(empty ? 0 : elements, dim.value);
    if (!product) {
      return ContractError(std::string(kind) + " " + io.name + " element count overflows");
    }
    elements = *product;
  }
  return ContractStatus::Ok();
}
}  // namespace

std::vector<int64_t> FixedShape(gsl::span<const Dim> dims) {
  std::vector<int64_t> shape;
  shape.reserve(dims.size());
  for (const Dim& d : dims) {
    shape.push_back(FixedExtent(d));
  }
  return shape;
}

const IoContract* ShapeContract::FindInputByOrtIndex(size_t ort_index) const {
  for (const IoContract& input : inputs) {
    if (input.ort_index == ort_index) {
      return &input;
    }
  }
  return nullptr;
}

ContractStatus ShapeContract::Validate() const {
  if (version != kVersion) {
    return ArtifactError("unsupported shape contract version " + std::to_string(version));
  }
  for (const SignatureEntry& entry : signature.inputs) {
    if (!entry.rank_known && (!entry.dims.empty() || !entry.symbols.empty())) {
      return ContractError("unknown-rank signature input " + entry.name + " declares dimensions");
    }
  }
  for (const auto* list : {&inputs, &outputs}) {
    const char* kind = list == &inputs ? "input" : "output";
    std::set<uint32_t> indices;
    for (const IoContract& io : *list) {
      if (!indices.insert(io.ort_index).second) {
        return ContractError(std::string("duplicate ") + kind + " index for " + io.name);
      }
      ContractStatus status = ValidateIo(io, kind);
      if (!status.IsOK()) {
        return status;
      }
    }
  }
  std::set<std::pair<bool, std::string>> physical_names;
  for (const PhysicalBinding& binding : physical) {
    if (!physical_names.insert({binding.is_input, binding.name}).second) {
      return ContractError("duplicate physical binding " + binding.name);
    }
  }
  return ContractStatus::Ok();
}

ContractStatus BuildPartitionContract(const InferenceContext& ctx,
                                      gsl::span<const PartitionIo> inputs,
                                      gsl::span<const PartitionIo> outputs,
                                      ShapeContract& contract) {
  auto collect = [&ctx](gsl::span<const PartitionIo> ios, const char* kind, std::vector<IoContract>& out) {
    out.clear();
    for (const PartitionIo& io : ios) {
      const TensorFact* fact = ctx.GetFact(io.name);
      if (fact == nullptr || !fact->rank_known) {
        return ContractError(std::string("partition ") + kind + " " + io.name + " has no proven rank");
      }
      IoContract entry{io.name, io.ort_index, fact->dtype, fact->dims, fact->padding};
      out.push_back(std::move(entry));
    }
    return ContractStatus::Ok();
  };
  ContractStatus status = collect(inputs, "input", contract.inputs);
  if (status.IsOK()) {
    status = collect(outputs, "output", contract.outputs);
  }
  return status.IsOK() ? contract.Validate() : status;
}

ContractStatus ValidateRunInput(const ShapeContract& contract, size_t ort_index, int32_t dtype,
                                gsl::span<const int64_t> shape) {
  const IoContract* input = contract.FindInputByOrtIndex(ort_index);
  if (input == nullptr) {
    return ContractStatus::Error(ContractErrorCategory::kBinding,
                                 "no contract for partition input index " + std::to_string(ort_index));
  }
  if (input->dtype != kDtypeUndefined && dtype != input->dtype) {
    return ContractStatus::Error(ContractErrorCategory::kBinding,
                                 "input " + input->name + " dtype " + std::to_string(dtype) + " does not match " +
                                     std::to_string(input->dtype));
  }
  const std::vector<int64_t> compiled_shape = FixedShape(input->dims);
  if (shape.size() != compiled_shape.size() || !std::equal(shape.begin(), shape.end(), compiled_shape.begin())) {
    return ContractStatus::Error(ContractErrorCategory::kBinding,
                                 "input " + input->name + " shape " + ShapeToString(shape) +
                                     " does not match the compiled shape " + ShapeToString(compiled_shape));
  }
  return ContractStatus::Ok();
}

ContractStatus BindToWrapper(ShapeContract& contract, gsl::span<const IoContract> wrapper_inputs,
                             gsl::span<const IoContract> wrapper_outputs) {
  // Core exports original declarations: outputs may be weaker than the contract, but exact inputs
  // must match the compiled shape. Verify the loaded physical bindings separately.
  auto dims_match = [](gsl::span<const Dim> restored, gsl::span<const Dim> wrapper, bool is_output) {
    if (restored.size() != wrapper.size()) {
      return false;
    }
    for (size_t a = 0; a < restored.size(); ++a) {
      const int64_t extent = FixedExtent(restored[a]);
      const bool ok = wrapper[a].IsExact() ? wrapper[a].value == extent : is_output || IsCapacity(restored[a]);
      if (!ok) {
        return false;
      }
    }
    return true;
  };
  auto bind = [&dims_match](std::vector<IoContract>& restored, gsl::span<const IoContract> wrapper,
                            const char* kind, bool is_output) {
    if (wrapper.size() != restored.size()) {
      return ArtifactError(std::string("contract has ") + std::to_string(restored.size()) + " " + kind +
                           "s but wrapper has " + std::to_string(wrapper.size()));
    }
    for (const IoContract& w : wrapper) {
      auto it = std::find_if(restored.begin(), restored.end(), [&](const IoContract& r) { return r.name == w.name; });
      const bool shape_matches = w.rank_known ? it != restored.end() && dims_match(it->dims, w.dims, is_output)
                                              : is_output;
      if (it == restored.end() || it->dtype != w.dtype || !shape_matches) {
        return ArtifactError(std::string("contract ") + kind + " does not match wrapper " + kind + " " + w.name);
      }
      it->ort_index = w.ort_index;
    }
    return ContractStatus::Ok();
  };
  ContractStatus status = bind(contract.inputs, wrapper_inputs, "input", false);
  if (status.IsOK()) {
    status = bind(contract.outputs, wrapper_outputs, "output", true);
  }
  return status.IsOK() ? contract.Validate() : status;
}

ContractStatus ValidatePhysicalBindings(const ShapeContract& contract, gsl::span<const PhysicalBinding> loaded) {
  if (contract.physical.size() != loaded.size()) {
    return ArtifactError("physical binding count " + std::to_string(contract.physical.size()) +
                         " does not match loaded graph (" + std::to_string(loaded.size()) + ")");
  }
  for (const PhysicalBinding& binding : loaded) {
    auto it = std::find_if(contract.physical.begin(), contract.physical.end(), [&](const PhysicalBinding& b) {
      return b.name == binding.name && b.is_input == binding.is_input;
    });
    if (it == contract.physical.end() || !(*it == binding)) {
      return ArtifactError("physical binding mismatch: contract " +
                           (it == contract.physical.end() ? std::string("<missing>") : DescribeBinding(*it)) +
                           " vs loaded " + DescribeBinding(binding));
    }
  }
  return ContractStatus::Ok();
}

// Serialization

namespace {
using json = nlohmann::json;

json DimToJson(const Dim& d) {
  json j;
  switch (d.kind) {
    case Dim::Kind::kExact:
      j["k"] = "x";
      j["v"] = d.value;
      break;
    case Dim::Kind::kSymbolic:
      j["k"] = "s";
      j["id"] = d.symbol;
      break;
    case Dim::Kind::kCapacity:
      j["k"] = "p";
      j["v"] = d.value;
      break;
    case Dim::Kind::kUnknown:
    default:
      j["k"] = "u";
      break;
  }
  return j;
}

json DimsToJson(gsl::span<const Dim> dims) {
  json arr = json::array();
  for (const Dim& d : dims) {
    arr.push_back(DimToJson(d));
  }
  return arr;
}

// Strict, non-throwing readers.
bool ReadInt(const json& value, int64_t& out) {
  if (!value.is_number_integer() ||
      (value.is_number_unsigned() &&
       value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))) {
    return false;
  }
  out = value.get<int64_t>();
  return true;
}

bool ReadInt(const json& j, const char* key, int64_t& out) {
  auto it = j.find(key);
  return it != j.end() && ReadInt(*it, out);
}

bool ReadInt32(const json& j, const char* key, int32_t& out) {
  int64_t v = 0;
  if (!ReadInt(j, key, v) || v < std::numeric_limits<int32_t>::min() ||
      v > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  out = static_cast<int32_t>(v);
  return true;
}

bool ReadUint(const json& value, uint32_t& out) {
  int64_t v = 0;
  if (!ReadInt(value, v) || v < 0 || v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  out = static_cast<uint32_t>(v);
  return true;
}

bool ReadUint(const json& j, const char* key, uint32_t& out) {
  auto it = j.find(key);
  return it != j.end() && ReadUint(*it, out);
}

bool ReadString(const json& j, const char* key, std::string& out) {
  auto it = j.find(key);
  if (it == j.end() || !it->is_string()) {
    return false;
  }
  out = it->get<std::string>();
  return true;
}

bool ReadArray(const json& j, const char* key, const json*& out) {
  auto it = j.find(key);
  if (it == j.end() || !it->is_array()) {
    return false;
  }
  out = &*it;
  return true;
}

bool ParseDim(const json& j, Dim& d) {
  std::string kind;
  if (!j.is_object() || !ReadString(j, "k", kind)) {
    return false;
  }
  if (kind == "x" || kind == "p") {
    d.kind = kind == "x" ? Dim::Kind::kExact : Dim::Kind::kCapacity;
    if (!ReadInt(j, "v", d.value)) {
      return false;
    }
  } else if (kind == "s") {
    d.kind = Dim::Kind::kSymbolic;
    if (!ReadString(j, "id", d.symbol)) {
      return false;
    }
  } else if (kind == "u") {
    d.kind = Dim::Kind::kUnknown;
  } else {
    return false;
  }
  return !j.contains("b");  // Count bounds are not part of the fixed-capacity format.
}

bool ParseDims(const json& j, const char* key, std::vector<Dim>& dims) {
  const json* arr = nullptr;
  if (!ReadArray(j, key, arr)) {
    return false;
  }
  for (const json& item : *arr) {
    Dim d;
    if (!ParseDim(item, d)) {
      return false;
    }
    dims.push_back(std::move(d));
  }
  return true;
}

}  // namespace

std::string SerializeContract(const ShapeContract& contract) {
  json j;
  j["schema"] = kSchemaName;
  j["version"] = contract.version;
  j["graph"] = contract.graph_name;
  j["backend"] = contract.backend;

  json signature = json::array();
  for (const SignatureEntry& entry : contract.signature.inputs) {
    signature.push_back(json{{"name", entry.name}, {"dtype", entry.dtype}, {"dims", entry.dims}, {"symbols", entry.symbols}});
    if (!entry.rank_known) {
      signature.back()["rank_known"] = false;
    }
  }
  j["signature"] = std::move(signature);

  for (const auto& [key, list] : {std::make_pair("inputs", &contract.inputs), std::make_pair("outputs", &contract.outputs)}) {
    json arr = json::array();
    for (const IoContract& io : *list) {
      json entry{{"name", io.name}, {"index", io.ort_index}, {"dtype", io.dtype}, {"dims", DimsToJson(io.dims)}};
      if (io.padding.kind == Padding::Kind::kFill) {
        entry["tail"] = json{{"k", "fill"}, {"v", io.padding.fill}};
      } else if (io.padding.kind == Padding::Kind::kUnspecified) {
        entry["tail"] = json{{"k", "unspecified"}};
      } else if (io.padding.kind == Padding::Kind::kUnresolved) {
        entry["tail"] = json{{"k", "unresolved"}};  // Invalid contracts must not lose this marker.
      }
      arr.push_back(std::move(entry));
    }
    j[key] = std::move(arr);
  }

  json physical = json::array();
  for (const PhysicalBinding& binding : contract.physical) {
    physical.push_back(json{{"name", binding.name}, {"input", binding.is_input}, {"qnn_dtype", binding.qnn_dtype}, {"dims", binding.dims}});
  }
  j["physical"] = std::move(physical);
  return j.dump();
}

ContractStatus DeserializeContract(const std::string& text, ShapeContract& contract) {
  contract = ShapeContract{};
  const json j = json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (j.is_discarded() || !j.is_object()) {
    return ArtifactError("shape contract is not valid JSON");
  }
  std::string schema;
  if (!ReadString(j, "schema", schema) || schema != kSchemaName) {
    return ArtifactError("shape contract schema is missing or unknown");
  }
  int64_t version = 0;
  if (!ReadInt(j, "version", version)) {
    return ArtifactError("shape contract version is missing");
  }
  if (version != ShapeContract::kVersion) {
    return ArtifactError("unsupported shape contract version " + std::to_string(version));
  }
  contract.version = static_cast<int>(version);
  if (!ReadString(j, "graph", contract.graph_name) || !ReadString(j, "backend", contract.backend)) {
    return ArtifactError("shape contract graph identity is missing");
  }

  const json* arr = nullptr;
  if (!ReadArray(j, "signature", arr)) {
    return ArtifactError("shape contract signature is missing");
  }
  for (const json& item : *arr) {
    SignatureEntry entry;
    const json* dims = nullptr;
    const json* symbols = nullptr;
    if (!item.is_object() || !ReadString(item, "name", entry.name) || !ReadInt32(item, "dtype", entry.dtype) ||
        !ReadArray(item, "dims", dims) || !ReadArray(item, "symbols", symbols)) {
      return ArtifactError("malformed signature entry");
    }
    if (item.contains("rank_known")) {
      if (!item["rank_known"].is_boolean()) {
        return ArtifactError("malformed signature rank presence");
      }
      entry.rank_known = item["rank_known"].get<bool>();
    }
    for (const json& d : *dims) {
      int64_t dim = 0;
      if (!ReadInt(d, dim)) {
        return ArtifactError("malformed signature dimension");
      }
      entry.dims.push_back(dim);
    }
    for (const json& s : *symbols) {
      if (!s.is_string()) {
        return ArtifactError("malformed signature symbol");
      }
      entry.symbols.push_back(s.get<std::string>());
    }
    contract.signature.inputs.push_back(std::move(entry));
  }

  for (const auto& [key, list] : {std::make_pair("inputs", &contract.inputs), std::make_pair("outputs", &contract.outputs)}) {
    if (!ReadArray(j, key, arr)) {
      return ArtifactError(std::string("shape contract ") + key + " are missing");
    }
    for (const json& item : *arr) {
      IoContract io;
      if (!item.is_object() || !ReadString(item, "name", io.name) || !ReadUint(item, "index", io.ort_index) ||
          !ReadInt32(item, "dtype", io.dtype) || !ParseDims(item, "dims", io.dims)) {
        return ArtifactError(std::string("malformed entry in shape contract ") + key);
      }
      if (item.contains("tail")) {
        const json& tail = item["tail"];
        std::string tail_kind;
        if (!tail.is_object() || !ReadString(tail, "k", tail_kind)) {
          return ArtifactError(std::string("malformed tail in shape contract ") + key);
        }
        if (tail_kind == "fill" && tail.contains("v") && tail["v"].is_number()) {
          io.padding = Padding::Fill(tail["v"].get<double>());
        } else if (tail_kind == "unspecified") {
          io.padding = Padding::Unspecified();
        } else {
          return ArtifactError(std::string("unknown tail in shape contract ") + key + ": " + tail_kind);
        }
      }
      list->push_back(std::move(io));
    }
  }

  if (!ReadArray(j, "physical", arr)) {
    return ArtifactError("shape contract physical bindings are missing");
  }
  for (const json& item : *arr) {
    PhysicalBinding binding;
    const json* dims = nullptr;
    auto is_input = item.is_object() ? item.find("input") : item.end();
    if (!item.is_object() || !ReadString(item, "name", binding.name) || is_input == item.end() ||
        !is_input->is_boolean() || !ReadInt32(item, "qnn_dtype", binding.qnn_dtype) || !ReadArray(item, "dims", dims)) {
      return ArtifactError("malformed physical binding");
    }
    binding.is_input = is_input->get<bool>();
    for (const json& d : *dims) {
      uint32_t dim = 0;
      if (!ReadUint(d, dim)) {
        return ArtifactError("malformed physical dimension");
      }
      binding.dims.push_back(dim);
    }
    contract.physical.push_back(std::move(binding));
  }

  ContractStatus valid = contract.Validate();
  if (!valid.IsOK()) {
    return ArtifactError("restored contract is invalid: " + valid.message);
  }
  return ContractStatus::Ok();
}

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
