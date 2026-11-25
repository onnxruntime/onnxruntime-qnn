// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Owned per-partition shape contract for dynamic input shapes: external compile signature S,
// the partition's exact/padded-capacity I/O interface and immutable physical bindings. Built
// during initialization, serialized into AOT artifacts and checked at Run without any compile
// context. Like qnn_shape_inference.h, it holds no ORT handles.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"

namespace onnxruntime {
namespace qnn {
namespace shape {

enum class ContractErrorCategory : uint8_t {
  kNone,
  kSignature,  // External S contradiction or mismatch.
  kInference,  // Inference contradiction.
  kContract,   // Missing exact shape, or an invalid mapping.
  kCapacity,   // A run-dependent count without a proven capacity.
  kArtifact,   // Malformed, unknown-version or mismatched AOT contract.
  kBinding,    // Actual partition input does not match its contract.
};

const char* ContractErrorCategoryName(ContractErrorCategory category);

struct ContractStatus {
  ContractErrorCategory category = ContractErrorCategory::kNone;
  std::string message;

  static ContractStatus Ok() { return {}; }
  static ContractStatus Error(ContractErrorCategory category, std::string message) {
    return {category, std::move(message)};
  }
  bool IsOK() const { return category == ContractErrorCategory::kNone; }
  std::string ToString() const;
};

// One external input of the compile signature S. Unresolved dims are -1.
struct SignatureEntry {
  std::string name;
  int32_t dtype = kDtypeUndefined;
  std::vector<int64_t> dims;
  std::vector<std::string> symbols;  // Original declaration symbols, kept for diagnostics.
};

struct CompileSignature {
  std::vector<SignatureEntry> inputs;

  bool IsComplete() const;
};

// Derives S from effective (already specialized) graph-input facts.
CompileSignature DeriveCompileSignature(const InferenceGraph& graph, const InferenceContext& ctx);

// One partition input or output. Each dim is exact, or a padded capacity: Dim::kCount with
// upper_bound = P, keeping the original logical count id. Shapes at Run are always fixed.
// A tensor with a capacity dim also declares what its padded elements hold.
struct IoContract {
  std::string name;
  uint32_t ort_index = 0;
  int32_t dtype = kDtypeUndefined;
  std::vector<Dim> dims;
  Padding padding;
};

// Compiled allocation shape: exact values, with capacity P for padded dims.
std::vector<int64_t> FixedShape(const std::vector<Dim>& dims);

// Immutable QNN-side descriptor captured after preparation or context load.
struct PhysicalBinding {
  std::string name;
  bool is_input = true;
  int32_t qnn_dtype = 0;
  std::vector<uint32_t> dims;

  bool operator==(const PhysicalBinding& other) const {
    return name == other.name && is_input == other.is_input && qnn_dtype == other.qnn_dtype && dims == other.dims;
  }
};

struct ShapeContract {
  // Readers reject any other version and ignore unknown keys. Bump it only when an older reader
  // must not silently ignore a change (new semantics); purely informative keys need no bump.
  static constexpr int kVersion = 1;

  int version = kVersion;
  std::string graph_name;
  std::string backend;
  CompileSignature signature;
  std::vector<IoContract> inputs;
  std::vector<IoContract> outputs;
  std::vector<PhysicalBinding> physical;

  // Rejects dims without an exact value or capacity, padding that does not match the presence of a
  // capacity dim, and duplicate indices or bindings.
  ContractStatus Validate() const;
  const IoContract* FindInputByOrtIndex(size_t ort_index) const;
};

struct PartitionIo {
  std::string name;
  uint32_t ort_index = 0;
};

// Builds a partition contract from partition-level facts. Every I/O dim must be exact or carry a
// proven capacity; otherwise Compile must fail initialization.
ContractStatus BuildPartitionContract(const InferenceContext& ctx,
                                      const std::vector<PartitionIo>& inputs,
                                      const std::vector<PartitionIo>& outputs,
                                      ShapeContract& contract);

// Validates one actual partition input before physical binding: dtype, rank and every dim must
// equal its exact value or capacity P. A padded input's extent never encodes a count.
ContractStatus ValidateRunInput(const ShapeContract& contract, size_t ort_index, int32_t dtype,
                                const std::vector<int64_t>& shape);

// AOT restore: matches the restored contract to the current wrapper's I/O by name and rebinds
// ORT indices (wrapper positions differ from the original fused node). Exact dims must match the
// wrapper; a capacity dim may be dynamic there, since the wrapper keeps the source declaration.
ContractStatus BindToWrapper(ShapeContract& contract, const std::vector<IoContract>& wrapper_inputs,
                             const std::vector<IoContract>& wrapper_outputs);
ContractStatus ValidatePhysicalBindings(const ShapeContract& contract, const std::vector<PhysicalBinding>& loaded);

std::string SerializeContract(const ShapeContract& contract);
ContractStatus DeserializeContract(const std::string& text, ShapeContract& contract);

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
