// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"

#include <cstring>
#include <filesystem>
#include <memory>
#include <unordered_set>

#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

namespace {
bool IsNull(const Ort::ConstValueInfo& value_info) {
  return static_cast<const OrtValueInfo*>(value_info) == nullptr;
}

std::unordered_set<std::string> ConstantInitializerNames(const Ort::ConstGraph& graph) {
  std::unordered_set<std::string> names;
  for (const Ort::ConstValueInfo& init : graph.GetInitializers()) {
    if (init.IsConstantInitializer()) {
      names.insert(init.GetName());
    }
  }
  return names;
}

void ReadAttributes(const Ort::ConstNode& node, shape::InferenceNode& out) {
  for (const Ort::ConstOpAttr& attr : node.GetAttributes()) {
    shape::AttributeValue value;
    switch (attr.GetType()) {
      case ORT_OP_ATTR_INT: {
        int64_t v = 0;
        if (attr.GetValue(v).IsOK()) {
          value.i = v;
        }
        break;
      }
      case ORT_OP_ATTR_INTS: {
        std::vector<int64_t> v;
        if (attr.GetValueArray(v).IsOK()) {
          value.ints = std::move(v);
        }
        break;
      }
      case ORT_OP_ATTR_STRING: {
        std::string v;
        if (attr.GetValue(v).IsOK()) {
          value.s = std::move(v);
        }
        break;
      }
      default:
        continue;  // Float/graph/tensor attributes are not needed by the registered rules.
    }
    out.attributes.emplace(attr.GetName(), std::move(value));
  }
}

// Small constant int32/int64 initializer contents (shape/axes/K style values only).
std::optional<std::vector<int64_t>> ReadSmallIntInitializer(const OrtApi& ort_api, const Ort::ConstGraph& graph,
                                                            const Ort::ConstValueInfo& init,
                                                            const shape::TensorFact& fact) {
  constexpr int64_t kMaxElements = 64;
  if ((fact.dtype != shape::kDtypeInt64 && fact.dtype != shape::kDtypeInt32) || !fact.rank_known ||
      fact.dims.size() > 1) {
    return std::nullopt;
  }
  const std::optional<int64_t> count = fact.CapacityElementCount();
  if (!count || *count > kMaxElements) {
    return std::nullopt;
  }
  const size_t elem_size = fact.dtype == shape::kDtypeInt64 ? sizeof(int64_t) : sizeof(int32_t);
  std::vector<uint8_t> bytes;
  const std::basic_string<ORTCHAR_T> model_path = graph.GetModelPath();
  Ort::Status status = utils::UnpackInitializerData(ort_api, init, std::filesystem::path(model_path), bytes,
                                                    static_cast<size_t>(*count) * elem_size);
  if (!status.IsOK()) {
    return std::nullopt;
  }
  std::vector<int64_t> values(static_cast<size_t>(*count));
  for (size_t i = 0; i < values.size(); ++i) {
    if (fact.dtype == shape::kDtypeInt64) {
      int64_t v = 0;
      std::memcpy(&v, bytes.data() + i * elem_size, elem_size);
      values[i] = v;
    } else {
      int32_t v = 0;
      std::memcpy(&v, bytes.data() + i * elem_size, elem_size);
      values[i] = v;
    }
  }
  return values;
}

void BuildGraph(const OrtApi& ort_api, const Ort::ConstGraph& graph, const std::string& scope,
                shape::InferenceGraph& out) {
  out = shape::InferenceGraph{};
  out.scope = scope;

  const std::unordered_set<std::string> constant_inits = ConstantInitializerNames(graph);
  for (const Ort::ConstValueInfo& input : graph.GetInputs()) {
    const std::string name = input.GetName();
    out.declared.emplace(name, ShapeFactFromValueInfo(input));
    if (constant_inits.count(name) == 0 && !input.IsConstantInitializer()) {
      out.input_names.push_back(name);
    }
  }
  for (const Ort::ConstValueInfo& output : graph.GetOutputs()) {
    out.output_names.push_back(output.GetName());
    out.declared.emplace(output.GetName(), ShapeFactFromValueInfo(output));
  }

  for (const Ort::ConstValueInfo& init : graph.GetInitializers()) {
    shape::InferenceInitializer entry;
    entry.name = init.GetName();
    entry.fact = ShapeFactFromValueInfo(init);
    // Initializers that are also graph inputs can be overridden at Run and must not be folded.
    entry.immutable = init.IsConstantInitializer();
    if (entry.immutable) {
      entry.int64_data = ReadSmallIntInitializer(ort_api, graph, init, entry.fact);
    }
    out.initializers.push_back(std::move(entry));
  }

  for (const Ort::ConstNode& node : graph.GetNodes()) {
    shape::InferenceNode n;
    n.name = node.GetName();
    n.domain = node.GetDomain();
    n.op_type = node.GetOperatorType();
    n.since_version = node.GetSinceVersion();
    for (const Ort::ConstValueInfo& in : node.GetInputs()) {
      n.inputs.push_back(IsNull(in) ? std::string{} : in.GetName());
    }
    for (const Ort::ConstValueInfo& o : node.GetOutputs()) {
      if (IsNull(o)) {
        n.outputs.emplace_back();
        continue;
      }
      const std::string name = o.GetName();
      n.outputs.push_back(name);
      out.declared.emplace(name, ShapeFactFromValueInfo(o));
    }
    ReadAttributes(node, n);
    for (const Ort::AttrNameSubgraph& sub : node.GetSubgraphs()) {
      auto nested = std::make_shared<shape::InferenceGraph>();
      BuildGraph(ort_api, sub.sub_graph, scope + "/" + n.name + "/" + sub.attr_name, *nested);
      n.subgraphs.emplace(sub.attr_name, std::move(nested));
    }
    out.nodes.push_back(std::move(n));
  }
}
}  // namespace

shape::TensorFact ShapeFactFromValueInfo(Ort::ConstValueInfo value_info) {
  shape::TensorFact fact;
  Ort::ConstTypeInfo type_info = value_info.TypeInfo();
  if (type_info.GetONNXType() != ONNX_TYPE_TENSOR) {
    return fact;  // Sequence/optional/map values stay unresolved.
  }
  auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
  fact.dtype = static_cast<int32_t>(tensor_info.GetElementType());
  if (!tensor_info.HasShape()) {
    return fact;
  }
  const std::vector<int64_t> dims = tensor_info.GetShape();
  const std::vector<const char*> symbols = tensor_info.GetSymbolicDimensions();
  fact.rank_known = true;
  fact.declared_rank_known = true;
  fact.declared_dims = dims;
  for (size_t i = 0; i < dims.size(); ++i) {
    const std::string symbol = i < symbols.size() && symbols[i] != nullptr ? symbols[i] : "";
    fact.declared_symbols.push_back(symbol);
    if (dims[i] >= 0) {
      fact.dims.push_back(shape::Dim::Exact(dims[i]));
    } else if (!symbol.empty()) {
      fact.dims.push_back(shape::Dim::Symbolic(symbol));
    } else {
      fact.dims.push_back(shape::Dim::Unknown());
    }
  }
  return fact;
}

Ort::Status BuildShapeInferenceGraph(const OrtApi& ort_api, const OrtGraph& graph, const std::string& scope,
                                     shape::InferenceGraph& out) {
  try {
    BuildGraph(ort_api, Ort::ConstGraph(&graph), scope, out);
  } catch (const Ort::Exception& e) {
    return MAKE_EP_FAIL((std::string("Failed to read graph for shape inference: ") + e.what()).c_str());
  }
  return Ort::Status();
}

Ort::Status GetNodeLogicalIo(const OrtGraph& graph, const OrtNode& node,
                             std::vector<shape::IoContract>& inputs,
                             std::vector<shape::IoContract>& outputs) {
  inputs.clear();
  outputs.clear();
  try {
    Ort::ConstGraph ort_graph(&graph);
    const std::unordered_set<std::string> constant_inits = ConstantInitializerNames(ort_graph);
    Ort::ConstNode ort_node(&node);
    const std::vector<Ort::ConstValueInfo> node_inputs = ort_node.GetInputs();
    for (size_t i = 0; i < node_inputs.size(); ++i) {
      if (IsNull(node_inputs[i])) {
        continue;
      }
      const std::string name = node_inputs[i].GetName();
      if (constant_inits.count(name) != 0) {
        continue;
      }
      const shape::TensorFact fact = ShapeFactFromValueInfo(node_inputs[i]);
      inputs.push_back({name, static_cast<uint32_t>(i), fact.dtype, fact.dims, shape::Padding{}});
    }
    const std::vector<Ort::ConstValueInfo> node_outputs = ort_node.GetOutputs();
    for (size_t i = 0; i < node_outputs.size(); ++i) {
      if (IsNull(node_outputs[i])) {
        continue;
      }
      const shape::TensorFact fact = ShapeFactFromValueInfo(node_outputs[i]);
      outputs.push_back({node_outputs[i].GetName(), static_cast<uint32_t>(i), fact.dtype, fact.dims, shape::Padding{}});
    }
  } catch (const Ort::Exception& e) {
    return MAKE_EP_FAIL((std::string("Failed to read node I/O for shape contract: ") + e.what()).c_str());
  }
  return Ort::Status();
}

Ort::Status MakeExactStaticShapeContract(const std::vector<shape::IoContract>& inputs,
                                         const std::vector<shape::IoContract>& outputs,
                                         shape::ShapeContract& contract) {
  contract = shape::ShapeContract{};
  contract.inputs = inputs;
  contract.outputs = outputs;
  for (const shape::IoContract& input : inputs) {
    shape::SignatureEntry entry{input.name, input.dtype, {}, {}};
    for (const shape::Dim& d : input.dims) {
      entry.dims.push_back(d.IsExact() ? d.value : -1);
    }
    contract.signature.inputs.push_back(std::move(entry));
  }
  for (const shape::IoContract& output : outputs) {
    // Artifacts without a contract never gain capacity semantics from absent metadata.
    for (const shape::Dim& d : output.dims) {
      RETURN_IF(!d.IsExact(), ("Context model without a shape contract has a non-static output: " +
                               output.name)
                                  .c_str());
    }
  }
  return ToOrtStatus(contract.Validate());
}

shape::PhysicalBinding MakePhysicalBinding(const QnnTensorWrapper& tensor, bool is_input) {
  shape::PhysicalBinding binding;
  binding.name = tensor.GetName();
  binding.is_input = is_input;
  binding.qnn_dtype = static_cast<int32_t>(tensor.GetTensorDataType());
  binding.dims = tensor.GetTensorDims();
  return binding;
}

Ort::Status ToOrtStatus(const shape::ContractStatus& status) {
  if (status.IsOK()) {
    return Ort::Status();
  }
  return MAKE_EP_FAIL(status.ToString().c_str());
}

}  // namespace qnn
}  // namespace onnxruntime
