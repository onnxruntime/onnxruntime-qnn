// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <string>
#include <unordered_map>

#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

// Gives each distinct (constant initializer, quantization parameters) pair its own tensor name, because QNN tensors
// are shared by name. Must outlive the QnnModelWrapper that resolves the alias names.
class SharedConstantResolver {
 public:
  // Returns the constant initializer with the given name, or nullptr.
  using ConstantLookup = std::function<const OrtValueInfo*(const std::string&)>;

  SharedConstantResolver(const OrtApi& ort_api, const OrtGraph& graph);
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(SharedConstantResolver);

  // Renames inputs that read a constant of `graph` with parameters that differ from its first use.
  void Apply(OrtNodeUnit& node_unit);

  // Same as above for units whose constants may live elsewhere, e.g. in an If branch graph.
  void Apply(OrtNodeUnit& node_unit, const ConstantLookup& find_constant);

  // Returns the ONNX name behind an alias, or `name` itself if it is not an alias.
  const std::string& GetOriginalName(const std::string& name) const;

 private:
  std::string MakeSignature(const OrtNodeUnitIODef& io_def, const ConstantLookup& find_constant) const;
  std::string MakeValueKey(const OrtValueInfo* value_info, const ConstantLookup& find_constant) const;

  const OrtApi& ort_api_;
  const OrtGraph& graph_;
  std::unordered_map<std::string, const OrtValueInfo*> graph_constants_;

  // ONNX name -> (signature -> tensor name).
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>> tensor_names_;
  std::unordered_map<std::string, std::string> alias_to_original_;
};

}  // namespace qnn
}  // namespace onnxruntime
