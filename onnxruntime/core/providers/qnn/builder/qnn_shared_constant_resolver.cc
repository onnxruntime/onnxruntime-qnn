// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_shared_constant_resolver.h"

#include <filesystem>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

namespace {

// Length-prefixed so that adjacent fields cannot run into each other.
void AppendField(std::string& signature, const std::string& field) {
  signature += std::to_string(field.size()) + ':' + field;
}

}  // namespace

SharedConstantResolver::SharedConstantResolver(const OrtApi& ort_api, const OrtGraph& graph)
    : ort_api_(ort_api), graph_(graph) {
  size_t num_initializers = 0;
  if (OrtStatus* status = ort_api_.Graph_GetNumInitializers(&graph_, &num_initializers); status != nullptr) {
    ort_api_.ReleaseStatus(status);
    return;
  }

  std::vector<const OrtValueInfo*> initializers(num_initializers);
  if (num_initializers == 0) {
    return;
  }

  if (OrtStatus* status = ort_api_.Graph_GetInitializers(&graph_, initializers.data(), initializers.size());
      status != nullptr) {
    ort_api_.ReleaseStatus(status);
    return;
  }

  for (const OrtValueInfo* value_info : initializers) {
    bool is_constant = false;
    if (OrtStatus* status = ort_api_.ValueInfo_IsConstantInitializer(value_info, &is_constant); status != nullptr) {
      ort_api_.ReleaseStatus(status);
      continue;
    }

    const char* name = nullptr;
    if (OrtStatus* status = ort_api_.GetValueInfoName(value_info, &name); status != nullptr) {
      ort_api_.ReleaseStatus(status);
      continue;
    }

    if (is_constant && name != nullptr) {
      graph_constants_.emplace(name, value_info);
    }
  }
}

void SharedConstantResolver::Apply(OrtNodeUnit& node_unit) {
  Apply(node_unit, [this](const std::string& name) -> const OrtValueInfo* {
    const auto it = graph_constants_.find(name);
    return it == graph_constants_.end() ? nullptr : it->second;
  });
}

void SharedConstantResolver::Apply(OrtNodeUnit& node_unit, const ConstantLookup& find_constant) {
  for (size_t i = 0; i < node_unit.Inputs().size(); ++i) {
    const OrtNodeUnitIODef& io_def = node_unit.Inputs()[i];

    // Inputs renamed by an earlier call keep their alias.
    if (!io_def.Exists() || alias_to_original_.count(io_def.name) != 0 || find_constant(io_def.name) == nullptr) {
      continue;
    }

    auto& names = tensor_names_[io_def.name];
    const std::string signature = MakeSignature(io_def, find_constant);
    auto it = names.find(signature);

    if (it == names.end()) {
      std::string tensor_name = io_def.name;

      // The first signature keeps the ONNX name.
      if (!names.empty()) {
        size_t suffix = names.size();
        do {
          tensor_name = io_def.name + "__qnn_dq" + std::to_string(suffix++);
        } while (find_constant(tensor_name) != nullptr || alias_to_original_.count(tensor_name) != 0);
        alias_to_original_.emplace(tensor_name, io_def.name);
      }

      it = names.emplace(signature, std::move(tensor_name)).first;
    }

    if (it->second != io_def.name) {
      node_unit.RenameInput(i, it->second);
    }
  }
}

const std::string& SharedConstantResolver::GetOriginalName(const std::string& name) const {
  const auto it = alias_to_original_.find(name);
  return it == alias_to_original_.end() ? name : it->second;
}

std::string SharedConstantResolver::MakeSignature(const OrtNodeUnitIODef& io_def,
                                                  const ConstantLookup& find_constant) const {
  std::string signature;
  if (!io_def.quant_param.has_value()) {
    return signature;
  }

  const auto& quant_param = *io_def.quant_param;
  AppendField(signature, MakeValueKey(quant_param.scale, find_constant));
  AppendField(signature, MakeValueKey(quant_param.zero_point, find_constant));
  AppendField(signature, quant_param.axis ? std::to_string(*quant_param.axis) : std::string());
  AppendField(signature, quant_param.block_size ? std::to_string(*quant_param.block_size) : std::string());
  return signature;
}

// Keys a constant by type and bytes. Other values (e.g. LPBQ scales produced by a DQ node) are keyed by name.
std::string SharedConstantResolver::MakeValueKey(const OrtValueInfo* value_info,
                                                 const ConstantLookup& find_constant) const {
  if (value_info == nullptr) {
    return std::string();
  }

  const char* name = nullptr;
  if (OrtStatus* status = ort_api_.GetValueInfoName(value_info, &name); status != nullptr || name == nullptr) {
    if (status != nullptr) {
      ort_api_.ReleaseStatus(status);
    }
    return std::string();
  }

  const std::string name_key = std::string("name:") + name;
  const OrtValueInfo* constant = find_constant(name);
  if (constant == nullptr) {
    return name_key;
  }

  const ORTCHAR_T* model_path = nullptr;
  if (OrtStatus* status = ort_api_.Graph_GetModelPath(&graph_, &model_path); status != nullptr) {
    ort_api_.ReleaseStatus(status);
    return name_key;
  }

  std::vector<uint8_t> bytes;
  ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  if (!utils::GetOnnxTensorElemDataType(constant, elem_type).IsOK() ||
      !utils::UnpackInitializerData(ort_api_, constant, std::filesystem::path(model_path), bytes).IsOK()) {
    return name_key;
  }

  return "data:" + std::to_string(elem_type) + ':' + std::string(bytes.begin(), bytes.end());
}

}  // namespace qnn
}  // namespace onnxruntime
