// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/runtime/interfaces/backend_types.h"

namespace onnxruntime {
namespace qnn {

class QnnModel;
class GraphInfo;

// Complete static declarations retain the existing path, including existing padded operators.
bool NeedsShapeHandling(const OrtGraph& graph, const Ort::Logger* logger = nullptr);

// Owns compile-only inference state; models retain their runtime contracts independently.
struct QnnEpShape {
  QnnEpShape() = default;
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnEpShape);

  void BuildCapabilityShapeContext(const OrtApi& api, const OrtGraph* graph, const Ort::Logger& logger);
  void ResetCompileState();
  Ort::Status BuildPartitionShapeContract(const OrtApi& api, const OrtGraph& graph, const OrtNode& fused_node,
                                          shape::InferenceContext& partition_context, shape::ShapeContract& contract,
                                          QnnBackendType backend, const Ort::Logger& logger);

  // Registry and adapter must outlive the inference contexts that reference them.
  const shape::RuleRegistry registry;
  std::unique_ptr<OrtShapeInference> standard_inference;
  std::unique_ptr<shape::InferenceContext> capability_context;
  std::optional<shape::InferenceSnapshot> snapshot;
  shape::CompileSignature signature;
};

// Model-owned contract and allocation shapes; no graph or backend handles are retained.
struct QnnModelShape {
  QnnModelShape() = default;
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnModelShape);

  enum class PhysicalBindingMode { kCapture,
                                   kVerify };

  std::vector<shape::PhysicalBinding> GetPhysicalBindings(
      const GraphInfo* graph_info, const std::unordered_map<std::string, std::string>* name_overrides = nullptr) const;
  Ort::Status AttachShapeContract(shape::ShapeContract incoming, PhysicalBindingMode mode,
                                  const GraphInfo* graph_info, QnnBackendType backend,
                                  const std::unordered_map<std::string, std::string>* name_overrides = nullptr);

  const shape::ShapeContract* GetShapeContract() const { return contract ? &*contract : nullptr; }
  const std::vector<int64_t>* GetOutputShape(size_t ort_index) const {
    auto it = output_shapes.find(ort_index);
    return it == output_shapes.end() ? nullptr : &it->second;
  }
  void Clear() {
    contract.reset();
    output_shapes.clear();
  }

 private:
  std::optional<shape::ShapeContract> contract;
  std::unordered_map<size_t, std::vector<int64_t>> output_shapes;
};

// Checks compiled input signatures against effective model inputs. Legacy artifacts are skipped.
Ort::Status ValidateArtifactSignatures(const OrtGraph* graph);

// Summarizes declaration mismatches in a single warning.
void LogShapeMismatches(const shape::InferenceContext& context, const std::string& where,
                        const Ort::Logger& logger);

// Restores the current wrapper's contract onto a loaded/shared model and verifies its backend.
Ort::Status RestoreShapeContract(QnnModel& qnn_model, const OrtGraph& graph, const OrtNode& fused_node,
                                 const OrtNode& ep_context_node, const std::string& expected_graph_name,
                                 const std::string& expected_backend, const Ort::Logger& logger);

}  // namespace qnn
}  // namespace onnxruntime
