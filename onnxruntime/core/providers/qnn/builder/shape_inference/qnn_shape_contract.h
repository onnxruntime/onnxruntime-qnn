// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Per-partition contract for one compile-time input-shape specialization, fixed exact/capacity
// I/O, capacity qualification and physical bindings. Exported/restored with AOT; Run needs no inference context
// or callback-scoped ORT handles.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"

namespace onnxruntime {
namespace qnn {
namespace shape {

// One external input of the compiled input signature. Unresolved dims are -1.
struct SignatureEntry {
  std::string name;
  int32_t dtype = kDtypeUndefined;  // Core-provided type, retained for binding validation.
  std::vector<int64_t> dims;
  std::vector<std::string> symbols;  // Original declaration symbols, kept for diagnostics.
  bool rank_known = true;            // An unused retained input may have no declared rank.
};

struct CompileSignature {
  std::vector<SignatureEntry> inputs;
};

// Derives the compiled input signature from specialized graph-input facts.
CompileSignature DeriveCompileSignature(const InferenceGraph& graph, const InferenceContext& ctx);

// Fixed public I/O and capacity qualification. No tail values or runtime counts are persisted.
// Lowering may omit public inputs from physical QNN bindings.
struct IoContract {
  std::string name;
  uint32_t ort_index = 0;
  int32_t dtype = kDtypeUndefined;
  std::vector<Dim> dims;
  CapacityQualification capacity_qualification = CapacityQualification::kNone;
  // Wrapper metadata may have no rank; a frozen partition contract always has one.
  bool rank_known = true;
};

// Compiled allocation shape: exact values, with capacity for padded dims.
std::vector<int64_t> FixedShape(gsl::span<const Dim> dims);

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

  // Rejects unresolved extents, missing qualification and duplicate indices or bindings.
  Ort::Status Validate() const;
};

struct PartitionIo {
  std::string name;
  uint32_t ort_index = 0;
};

// Builds a partition contract from partition-level facts. Every I/O dim must be exact or carry a
// proven capacity; otherwise Compile must fail initialization.
Ort::Status BuildPartitionContract(const InferenceContext& ctx,
                                   gsl::span<const PartitionIo> inputs,
                                   gsl::span<const PartitionIo> outputs,
                                   ShapeContract& contract);

// Validates one actual partition input before physical binding: dtype, rank and every dim must
// equal its compiled exact value or capacity. A padded input's extent never encodes a count.
Ort::Status ValidateRunInput(const IoContract& input, int32_t dtype,
                             gsl::span<const int64_t> shape);

// AOT restore: matches the restored contract to the current wrapper's I/O by name and rebinds
// ORT indices (wrapper positions differ from the original fused node). Known wrapper dimensions
// must agree; output declarations may remain dynamic, but exact inputs must match the compiled shape.
Ort::Status BindToWrapper(ShapeContract& contract, gsl::span<const IoContract> wrapper_inputs,
                          gsl::span<const IoContract> wrapper_outputs);
Ort::Status ValidatePhysicalBindings(const ShapeContract& contract, gsl::span<const PhysicalBinding> loaded);

std::string SerializeContract(const ShapeContract& contract);
Ort::Status DeserializeContract(const std::string& text, ShapeContract& contract);

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
