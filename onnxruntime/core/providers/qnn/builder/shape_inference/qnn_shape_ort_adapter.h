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

// Main-graph scope name. Partition views share it because ORT keeps value names stable between
// the full graph and the fused subgraph it hands to Compile.
constexpr const char* kShapeMainScope = "main";

shape::TensorFact ShapeFactFromValueInfo(Ort::ConstValueInfo value_info);

Ort::Status BuildShapeInferenceGraph(const OrtApi& ort_api, const OrtGraph& graph, const std::string& scope,
                                     shape::InferenceGraph& out);

// Logical I/O of a fused/EPContext node in ORT kernel-context order; constant initializers are
// excluded from inputs but keep their original ORT index positions.
Ort::Status GetNodeLogicalIo(const OrtGraph& graph, const OrtNode& node,
                             std::vector<shape::IoContract>& inputs,
                             std::vector<shape::IoContract>& outputs);

// Exact-static contract from node metadata, for artifacts without a contract or when partition
// inference is unavailable. Never grants count semantics.
Ort::Status MakeExactStaticShapeContract(const std::vector<shape::IoContract>& inputs,
                                         const std::vector<shape::IoContract>& outputs,
                                         shape::ShapeContract& contract);

shape::PhysicalBinding MakePhysicalBinding(const QnnTensorWrapper& tensor, bool is_input);

Ort::Status ToOrtStatus(const shape::ContractStatus& status);

}  // namespace qnn
}  // namespace onnxruntime
