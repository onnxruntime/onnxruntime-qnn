// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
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
        } else {
          out.attributes_complete = false;
        }
        break;
      }
      case ORT_OP_ATTR_INTS: {
        std::vector<int64_t> v;
        if (attr.GetValueArray(v).IsOK()) {
          value.ints = std::move(v);
        } else {
          out.attributes_complete = false;
        }
        break;
      }
      case ORT_OP_ATTR_STRING: {
        std::string v;
        if (attr.GetValue(v).IsOK()) {
          value.s = std::move(v);
        } else {
          out.attributes_complete = false;
        }
        break;
      }
      case ORT_OP_ATTR_FLOAT: {
        float v = 0;
        if (attr.GetValue(v).IsOK()) {
          value.f = v;
        } else {
          out.attributes_complete = false;
        }
        break;
      }
      case ORT_OP_ATTR_FLOATS: {
        std::vector<float> v;
        if (attr.GetValueArray(v).IsOK()) {
          value.floats = std::move(v);
        } else {
          out.attributes_complete = false;
        }
        break;
      }
      default:
        out.attributes_complete = false;
        continue;
    }
    out.attributes.emplace(attr.GetName(), std::move(value));
  }
}

// Small constant int32/int64 initializer contents (shape/axes/K style values only).
std::optional<std::vector<int64_t>> ReadSmallIntInitializer(const OrtApi& ort_api, const Ort::ConstGraph& graph,
                                                            const Ort::ConstValueInfo& init,
                                                            const shape::TensorFact& fact) {
  if ((fact.dtype != shape::kDtypeInt64 && fact.dtype != shape::kDtypeInt32) || !fact.rank_known ||
      fact.dims.size() > 1) {
    return std::nullopt;
  }
  const std::optional<int64_t> count = fact.CapacityElementCount();
  if (!count || *count > static_cast<int64_t>(shape::kMaxCompileValues)) {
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
    size_t num_subgraphs = 0;
    Ort::ThrowOnError(ort_api.Node_GetNumSubgraphs(static_cast<const OrtNode*>(node), &num_subgraphs));
    n.has_subgraphs = num_subgraphs != 0;
    out.nodes.push_back(std::move(n));
  }
}
}  // namespace

OrtShapeInference::~OrtShapeInference() {
  if (env_ != nullptr) {
    api_.ReleaseEnv(env_);
  }
}

shape::StandardInference OrtShapeInference::CompileInference() {
  return [this](const shape::InferenceNode& node,
                gsl::span<const std::optional<shape::TensorFact>> inputs,
                gsl::span<const int32_t> output_dtypes,
                std::vector<std::optional<shape::TensorFact>>& outputs, std::string& diagnostic) {
    return InferCompileShapes(node, inputs, output_dtypes, outputs, diagnostic);
  };
}

bool OrtShapeInference::InferCompileShapes(const shape::InferenceNode& node,
                                           gsl::span<const std::optional<shape::TensorFact>> inputs,
                                           gsl::span<const int32_t> output_dtypes,
                                           std::vector<std::optional<shape::TensorFact>>& outputs,
                                           std::string& diagnostic) {
  outputs.assign(node.outputs.size(), std::nullopt);
  diagnostic.clear();
#if defined(ORT_MINIMAL_BUILD)
  diagnostic = "standard shape inference requires the full-build Model Editor API";
  return false;
#else
  const OrtApi& ort_api = api_;
  constexpr int kMaxModelEditorOpset = 127;  // One positive protobuf varint byte in the bootstrap.
  const OrtModelEditorApi* model_editor_api = ort_api.GetModelEditorApi != nullptr ? ort_api.GetModelEditorApi() : nullptr;
  if (model_editor_api == nullptr || (node.domain != "" && node.domain != "ai.onnx") ||
      !node.attributes_complete || node.has_subgraphs || node.since_version <= 0 ||
      node.since_version > kMaxModelEditorOpset || inputs.size() != node.inputs.size() || output_dtypes.size() != node.outputs.size()) {
    diagnostic = "standard inference view unavailable for this domain, opset or attributes";
    return false;
  }
  try {
    if (env_ == nullptr) {
      Ort::ThrowOnError(ort_api.CreateEnv(ORT_LOGGING_LEVEL_ERROR, "qnn_shape_inference", &env_));
    }
    OrtSessionOptions* options = nullptr;
    DeferOrtRelease<OrtSessionOptions> release_options(&options, ort_api.ReleaseSessionOptions);
    Ort::ThrowOnError(ort_api.CreateSessionOptions(&options));
    Ort::ThrowOnError(ort_api.SetIntraOpNumThreads(options, 1));
    Ort::ThrowOnError(ort_api.SetInterOpNumThreads(options, 1));

    // Fixed, empty ONNX envelope (IR 9, graph name "shape", one ONNX opset import). Only the
    // one-byte opset changes. Actual nodes, attributes and tensors use typed public editor APIs;
    // no generic serializer, ONNX/Protobuf dependency or original graph is required.
    uint8_t bootstrap[] = {0x08, 0x09, 0x3a, 0x07, 0x12, 0x05, 's', 'h', 'a', 'p', 'e',
                           0x42, 0x04, 0x0a, 0x00, 0x10, 0x00};
    bootstrap[sizeof(bootstrap) - 1] = static_cast<uint8_t>(node.since_version);
    OrtSession* session = nullptr;
    DeferOrtRelease<OrtSession> release_session(&session, ort_api.ReleaseSession);
    Ort::ThrowOnError(model_editor_api->CreateModelEditorSessionFromArray(env_, bootstrap, sizeof(bootstrap), options, &session));
    OrtGraph* graph = nullptr;
    DeferOrtRelease<OrtGraph> release_graph(&graph, ort_api.ReleaseGraph);
    Ort::ThrowOnError(model_editor_api->CreateGraph(&graph));

    std::map<std::string, shape::Dim> symbols;
    std::map<std::string, std::string> symbol_names;
    std::vector<shape::TensorFact> view_inputs;
    std::vector<OrtValueInfo*> graph_inputs;
    graph_inputs.reserve(inputs.size());
    DeferOrtRelease<OrtValueInfo> release_inputs(nullptr, ort_api.ReleaseValueInfo);
    // Reserve keeps the arrays behind the release guards stable until ownership transfers.
    view_inputs.reserve(inputs.size());
    auto add_value = [&](const std::string& name, const shape::TensorFact& fact, std::vector<OrtValueInfo*>& values) {
      OrtTensorTypeAndShapeInfo* tensor = nullptr;
      DeferOrtRelease<OrtTensorTypeAndShapeInfo> release_tensor(&tensor, ort_api.ReleaseTensorTypeAndShapeInfo);
      Ort::ThrowOnError(ort_api.CreateTensorTypeAndShapeInfo(&tensor));
      Ort::ThrowOnError(ort_api.SetTensorElementType(tensor, static_cast<ONNXTensorElementDataType>(fact.dtype)));
      if (fact.rank_known) {
        std::vector<int64_t> dims;
        std::vector<std::string> names;
        for (const shape::Dim& dim : fact.dims) {
          dims.push_back(dim.IsFixed() ? dim.value : -1);
          std::string symbol;
          if (!dim.IsFixed() && !dim.symbol.empty()) {
            const std::string key = std::to_string(static_cast<int>(dim.kind)) + ":" + dim.symbol;
            auto [it, inserted] = symbol_names.emplace(key, "qnn_dim_" + std::to_string(symbol_names.size()));
            symbol = it->second;
            if (inserted) {
              symbols.emplace(symbol, dim);
            }
          }
          names.push_back(std::move(symbol));
        }
        Ort::ThrowOnError(ort_api.SetDimensions(tensor, dims.data(), dims.size()));
        std::vector<const char*> ptrs;
        for (const std::string& name_value : names) {
          ptrs.push_back(name_value.c_str());
        }
        Ort::ThrowOnError(ort_api.SetSymbolicDimensions(tensor, ptrs.data(), ptrs.size()));
      }
      OrtTypeInfo* type = nullptr;
      DeferOrtRelease<OrtTypeInfo> release_type(&type, ort_api.ReleaseTypeInfo);
      Ort::ThrowOnError(model_editor_api->CreateTensorTypeInfo(tensor, &type));
      OrtValueInfo* value = nullptr;
      DeferOrtRelease<OrtValueInfo> release_value(&value, ort_api.ReleaseValueInfo);
      Ort::ThrowOnError(model_editor_api->CreateValueInfo(name.c_str(), type, &value));
      values.push_back(value);
      value = nullptr;
    };

    // Map repeated input names once. Sample data and overridable initializer contents are never
    // supplied. Only small, exact immutable control values become view initializers.
    std::unordered_set<std::string> added;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (node.inputs[i].empty() || !added.insert(node.inputs[i]).second) {
        continue;
      }
      if (!inputs[i] || inputs[i]->dtype == shape::kDtypeUndefined) {
        throw std::runtime_error("standard inference input type is unresolved");
      }
      shape::TensorFact fact = *inputs[i];
      const bool immutable_values = fact.compile_values && fact.compile_values->size() <= shape::kMaxCompileValues &&
                                    (fact.dtype == shape::kDtypeInt64 || fact.dtype == shape::kDtypeInt32) && fact.HasExactShape() &&
                                    fact.CapacityElementCount() == static_cast<int64_t>(fact.compile_values->size()) &&
                                    fact.padding.kind == shape::Padding::Kind::kNone;
      if (!immutable_values) {
        // A static tensor shape does not make its contents compile-known.
        add_value(node.inputs[i], fact, graph_inputs);
        release_inputs.objects_ = graph_inputs.data();
        release_inputs.count_ = graph_inputs.size();
        view_inputs.push_back(fact);
        continue;
      }
      OrtAllocator* allocator = nullptr;
      Ort::ThrowOnError(ort_api.GetAllocatorWithDefaultOptions(&allocator));
      OrtValue* value = nullptr;
      DeferOrtRelease<OrtValue> release_value(&value, ort_api.ReleaseValue);
      const std::vector<int64_t> dims = *fact.ExactShape();
      Ort::ThrowOnError(ort_api.CreateTensorAsOrtValue(allocator, dims.data(), dims.size(),
                                                       static_cast<ONNXTensorElementDataType>(fact.dtype), &value));
      void* data = nullptr;
      Ort::ThrowOnError(ort_api.GetTensorMutableData(value, &data));
      for (size_t j = 0; j < fact.compile_values->size(); ++j) {
        const int64_t v = (*fact.compile_values)[j];
        if (fact.dtype == shape::kDtypeInt64) {
          static_cast<int64_t*>(data)[j] = v;
        } else {
          if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("control value is not representable as int32");
          }
          static_cast<int32_t*>(data)[j] = static_cast<int32_t>(v);
        }
      }
      Ort::ThrowOnError(model_editor_api->AddInitializerToGraph(graph, node.inputs[i].c_str(), value, false));
      value = nullptr;
    }
    Ort::ThrowOnError(model_editor_api->SetGraphInputs(graph, graph_inputs.data(), graph_inputs.size()));
    // Older editor implementations transfer ownership without clearing the supplied slots.
    release_inputs.objects_ = nullptr;

    std::vector<OrtValueInfo*> graph_outputs;
    graph_outputs.reserve(node.outputs.size());
    DeferOrtRelease<OrtValueInfo> release_outputs(nullptr, ort_api.ReleaseValueInfo);
    std::vector<size_t> output_indices;
    for (size_t i = 0; i < node.outputs.size(); ++i) {
      if (node.outputs[i].empty()) {
        continue;
      }
      // The public editor requires a concrete element type even for unknown-rank outputs.
      // Reuse Core's type inference result, never guess it from the first input or an op table.
      if (output_dtypes[i] == shape::kDtypeUndefined) {
        throw std::runtime_error("standard inference output dtype is unresolved");
      }
      shape::TensorFact output;
      output.dtype = output_dtypes[i];
      add_value(node.outputs[i], output, graph_outputs);
      release_outputs.objects_ = graph_outputs.data();
      release_outputs.count_ = graph_outputs.size();
      output_indices.push_back(i);
    }
    if (graph_outputs.empty()) {
      throw std::runtime_error("standard inference view has no outputs");
    }
    Ort::ThrowOnError(model_editor_api->SetGraphOutputs(graph, graph_outputs.data(), graph_outputs.size()));
    release_outputs.objects_ = nullptr;

    std::vector<OrtOpAttr*> attrs(node.attributes.size(), nullptr);
    DeferOrtRelease<OrtOpAttr> release_attrs(attrs.data(), attrs.size(), ort_api.ReleaseOpAttr);
    size_t attr_index = 0;
    for (const auto& [name, attr] : node.attributes) {
      const void* data = nullptr;
      int len = 1;
      OrtOpAttrType type;
      if (attr.i) {
        data = &*attr.i;
        type = ORT_OP_ATTR_INT;
      } else if (attr.ints) {
        data = attr.ints->data();
        len = static_cast<int>(attr.ints->size());
        type = ORT_OP_ATTR_INTS;
      } else if (attr.s) {
        data = attr.s->data();
        len = static_cast<int>(attr.s->size());
        type = ORT_OP_ATTR_STRING;
      } else if (attr.f) {
        data = &*attr.f;
        type = ORT_OP_ATTR_FLOAT;
      } else if (attr.floats) {
        data = attr.floats->data();
        len = static_cast<int>(attr.floats->size());
        type = ORT_OP_ATTR_FLOATS;
      } else {
        throw std::runtime_error("standard inference attribute is unresolved");
      }
      Ort::ThrowOnError(ort_api.CreateOpAttr(name.c_str(), data, len, type, &attrs[attr_index++]));
    }
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    for (const std::string& name : node.inputs) {
      input_names.push_back(name.c_str());
    }
    for (const std::string& name : node.outputs) {
      output_names.push_back(name.c_str());
    }
    OrtNode* view_node = nullptr;
    DeferOrtRelease<OrtNode> release_node(&view_node, ort_api.ReleaseNode);
    Ort::ThrowOnError(model_editor_api->CreateNode(node.op_type.c_str(), "", "inference", input_names.data(), input_names.size(),
                                                   output_names.data(), output_names.size(), attrs.data(), attrs.size(), &view_node));
    // CreateNode copies and consumes the attributes on supported ORT versions.
    release_attrs.objects_ = nullptr;
    Ort::ThrowOnError(model_editor_api->AddNodeToGraph(graph, view_node));
    view_node = nullptr;
    const char* domain = "";
    OrtModel* model = nullptr;
    DeferOrtRelease<OrtModel> release_model(&model, ort_api.ReleaseModel);
    Ort::ThrowOnError(model_editor_api->CreateModel(&domain, &node.since_version, 1, &model));
    Ort::ThrowOnError(model_editor_api->AddGraphToModel(model, graph));
    graph = nullptr;
    Ort::ThrowOnError(model_editor_api->ApplyModelToModelEditorSession(session, model));

    auto read_fact = [&](size_t index, bool input) {
      OrtTypeInfo* info = nullptr;
      DeferOrtRelease<OrtTypeInfo> release_info(&info, ort_api.ReleaseTypeInfo);
      Ort::ThrowOnError(input ? ort_api.SessionGetInputTypeInfo(session, index, &info)
                              : ort_api.SessionGetOutputTypeInfo(session, index, &info));
      shape::TensorFact fact;
      auto tensor = Ort::ConstTypeInfo(info).GetTensorTypeAndShapeInfo();
      fact.dtype = static_cast<int32_t>(tensor.GetElementType());
      fact.rank_known = tensor.HasShape();
      if (fact.rank_known) {
        const auto dims = tensor.GetShape();
        const auto names = tensor.GetSymbolicDimensions();
        for (size_t i = 0; i < dims.size(); ++i) {
          auto symbol = symbols.find(names[i] != nullptr ? names[i] : "");
          fact.dims.push_back(dims[i] >= 0 ? shape::Dim::Exact(dims[i]) : (symbol != symbols.end() ? symbol->second : shape::Dim::Unknown()));
        }
      }
      return fact;
    };
    // Some editor versions lose non-first-axis symbols. Reject results if the view changed input
    // facts; declarations and any compatible registered supplements still apply.
    for (size_t i = 0; i < view_inputs.size(); ++i) {
      const auto actual = read_fact(i, true);
      shape::TensorFact expected = view_inputs[i];
      for (shape::Dim& dim : expected.dims) {
        if (dim.IsFixed()) {
          dim = shape::Dim::Exact(dim.value);
        }
      }
      if (actual.dtype != expected.dtype || actual.rank_known != expected.rank_known || actual.dims != expected.dims) {
        throw std::runtime_error("Model Editor did not preserve the inference view input facts");
      }
    }
    const bool capacity_input = std::any_of(inputs.begin(), inputs.end(), [](const auto& input) {
      return input && (input->HasCapacityDims() || input->padding.kind != shape::Padding::Kind::kNone);
    });
    for (size_t i = 0; i < output_indices.size(); ++i) {
      outputs[output_indices[i]] = read_fact(i, false);
      if (capacity_input) {
        // Standard inference proves numeric dimensions, not padding-safe execution.
        outputs[output_indices[i]]->padding = shape::Padding::Unresolved();
      }
    }
    return true;
  } catch (const std::exception& e) {
    outputs.assign(node.outputs.size(), std::nullopt);
    diagnostic = std::string("standard shape inference unresolved: ") + e.what();
    return false;
  }
#endif
}

void RefineCompileShape(OrtNodeUnitIODef& tensor, const shape::InferenceContext& context) {
  const shape::TensorFact* fact = context.GetFact(tensor.name);
  if (fact == nullptr || !fact->HasFixedShape() || fact->padding.kind == shape::Padding::Kind::kUnresolved ||
      (fact->HasCapacityDims() && fact->padding.kind == shape::Padding::Kind::kNone) ||
      (tensor.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED && static_cast<int32_t>(tensor.type) != fact->dtype)) {
    return;
  }
  const std::vector<int64_t> dims = *fact->CompileShape();
  if (tensor.shape) {
    if (tensor.shape->size() != dims.size()) {
      return;
    }
    for (size_t i = 0; i < dims.size(); ++i) {
      if ((*tensor.shape)[i] >= 0 && (*tensor.shape)[i] != dims[i]) {
        return;
      }
    }
  }
  tensor.shape = dims;
  if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
    tensor.type = static_cast<ONNXTensorElementDataType>(fact->dtype);
  }
}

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
  for (size_t i = 0; i < dims.size(); ++i) {
    const std::string symbol = i < symbols.size() && symbols[i] != nullptr ? symbols[i] : "";
    if (dims[i] >= 0) {
      fact.dims.push_back(shape::Dim::Exact(dims[i]));
    } else if (!symbol.empty()) {
      fact.dims.push_back(shape::Dim::Symbolic(symbol));
    } else {
      fact.dims.push_back(shape::Dim::Unknown());
    }
    fact.dims.back().symbol = symbol;
  }
  return fact;
}

void RefineNodeUnitShapes(OrtNodeUnit& node_unit, const shape::InferenceContext& context) {
  node_unit.UpdateIODefs([&context](OrtNodeUnitIODef& tensor) { RefineCompileShape(tensor, context); });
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

Ort::Status GetNodeIo(const OrtGraph& graph, const OrtNode& node,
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
      inputs.push_back({name, static_cast<uint32_t>(i), fact.dtype, fact.dims, shape::Padding{}, fact.rank_known});
    }
    const std::vector<Ort::ConstValueInfo> node_outputs = ort_node.GetOutputs();
    for (size_t i = 0; i < node_outputs.size(); ++i) {
      if (IsNull(node_outputs[i])) {
        continue;
      }
      const shape::TensorFact fact = ShapeFactFromValueInfo(node_outputs[i]);
      outputs.push_back({node_outputs[i].GetName(), static_cast<uint32_t>(i), fact.dtype, fact.dims, shape::Padding{},
                         fact.rank_known});
    }
  } catch (const Ort::Exception& e) {
    return MAKE_EP_FAIL((std::string("Failed to read node I/O for shape contract: ") + e.what()).c_str());
  }
  return Ort::Status();
}

Ort::Status MakeExactStaticShapeContract(gsl::span<const shape::IoContract> inputs,
                                         gsl::span<const shape::IoContract> outputs,
                                         shape::ShapeContract& contract) {
  contract = shape::ShapeContract{};
  contract.inputs.assign(inputs.begin(), inputs.end());
  contract.outputs.assign(outputs.begin(), outputs.end());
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
