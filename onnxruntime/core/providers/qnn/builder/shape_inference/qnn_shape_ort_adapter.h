// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Adapter between the public ORT API and the pure shape-inference/contract modules. Every value is
// copied; no OrtGraph/OrtNode/OrtValueInfo handle survives the call.

#pragma once

#include <string>
#include <vector>

#include "core/providers/qnn/builder/shape_inference/qnn_shape_contract.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class QnnTensorWrapper;

// Public Model Editor load/apply/query only: no Initialize, Finalize or Run. One service is owned
// by the compiling EP; opaque-context loading and runtime execution never call it.
class OrtShapeInference {
 public:
  explicit OrtShapeInference(const OrtApi& api) : api_(api) {}
  ~OrtShapeInference();
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(OrtShapeInference);

  shape::StandardInference CompileInference();
  // The public editor requires output element types; pass Core's results in output slot order.
  // Unknown types stay unresolved rather than being guessed from inputs.
  bool InferCompileShapes(const shape::InferenceNode& node,
                          gsl::span<const std::optional<shape::TensorFact>> inputs,
                          gsl::span<const int32_t> output_dtypes,
                          std::vector<std::optional<shape::TensorFact>>& outputs, std::string& diagnostic);

 private:
  const OrtApi& api_;
  OrtEnv* env_ = nullptr;
};

// Refines copied metadata with compatible fixed shapes and qualified padding semantics.
// Original graph declarations and quantization information stay unchanged.
void RefineCompileShape(OrtNodeUnitIODef& tensor, const shape::InferenceContext& context);
void RefineNodeUnitShapes(OrtNodeUnit& node_unit, const shape::InferenceContext& context);

// Main-graph scope name. Partition views share it because ORT keeps value names stable between
// the full graph and the fused subgraph it hands to Compile.
constexpr const char* kShapeMainScope = "main";

shape::TensorFact ShapeFactFromValueInfo(Ort::ConstValueInfo value_info);

Ort::Status BuildShapeInferenceGraph(const OrtApi& ort_api, const OrtGraph& graph, const std::string& scope,
                                     shape::InferenceGraph& out);

// I/O of a fused/EPContext node in ORT kernel-context order; constant initializers are
// excluded from inputs but keep their original ORT index positions.
Ort::Status GetNodeIo(const OrtGraph& graph, const OrtNode& node,
                      std::vector<shape::IoContract>& inputs,
                      std::vector<shape::IoContract>& outputs);

// Exact-static contract from node metadata, for artifacts without a contract or when partition
// inference is unavailable. Never grants capacity semantics.
Ort::Status MakeExactStaticShapeContract(gsl::span<const shape::IoContract> inputs,
                                         gsl::span<const shape::IoContract> outputs,
                                         shape::ShapeContract& contract);

shape::PhysicalBinding MakePhysicalBinding(const QnnTensorWrapper& tensor, bool is_input);

Ort::Status ToOrtStatus(const shape::ContractStatus& status);

}  // namespace qnn
}  // namespace onnxruntime
