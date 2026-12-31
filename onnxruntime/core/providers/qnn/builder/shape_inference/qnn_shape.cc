// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// Copyright (c) Microsoft Corporation. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gsl/span"

#include "core/providers/qnn/builder/onnx_ctx_model_helper.h"
#include "core/providers/qnn/builder/qnn_model.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"
#include "core/providers/qnn/runtime/interfaces/backend_types.h"

namespace onnxruntime {
namespace qnn {

namespace {
// Existing input lowering can remove size-1 axes, including all axes for a 0D scalar.
bool CanRemoveSingletonDims(gsl::span<const uint32_t> logical, gsl::span<const uint32_t> physical) {
  size_t axis = 0;
  for (uint32_t dim : logical) {
    if (axis < physical.size() && dim == physical[axis]) {
      ++axis;
    } else if (dim != 1) {
      return false;
    }
  }
  return axis == physical.size();
}

shape::CompileSignature DeriveCompileSignature(const shape::ShapeInferenceGraph& graph, const shape::InferenceContext& ctx) {
  shape::CompileSignature signature;
  for (const std::string& name : graph.input_names) {
    shape::SignatureEntry entry;
    entry.name = name;
    entry.rank_known = false;
    if (const auto* fact = ctx.GetFact(name)) {
      entry.rank_known = fact->rank_known;
      entry.dtype = fact->dtype;
      for (const auto& dim : fact->dims) {
        entry.dims.push_back(dim.IsFixed() ? dim.value : -1);
        entry.symbols.push_back(dim.symbol);
      }
    }
    signature.inputs.push_back(std::move(entry));
  }
  return signature;
}
}  // namespace

bool HasNonStaticTensorMetadata(const OrtGraph& graph, const Ort::Logger& logger) {
  try {
    auto is_static = [](const Ort::ConstValueInfo& value) {
      if (static_cast<const OrtValueInfo*>(value) == nullptr) {
        return true;  // Absent optional input/output.
      }
      const auto type = value.TypeInfo();
      if (type.GetONNXType() != ONNX_TYPE_TENSOR) {
        return false;
      }
      const auto tensor = type.GetTensorTypeAndShapeInfo();
      const auto dims = tensor.GetShape();
      return tensor.HasShape() && tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED &&
             std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim >= 0; });
    };
    const Ort::ConstGraph view(&graph);
    for (const auto& value : view.GetInputs()) {
      if (!is_static(value)) {
        return true;
      }
    }
    for (const auto& value : view.GetOutputs()) {
      if (!is_static(value)) {
        return true;
      }
    }
    for (const auto& node : view.GetNodes()) {
      for (const auto& subgraph : node.GetSubgraphs()) {
        const OrtGraph* nested = static_cast<const OrtGraph*>(subgraph.sub_graph);
        if (nested == nullptr || HasNonStaticTensorMetadata(*nested, logger)) {
          return true;
        }
      }
      const auto inputs = node.GetInputs();
      const auto outputs = node.GetOutputs();
      if (!std::all_of(inputs.begin(), inputs.end(), is_static) ||
          !std::all_of(outputs.begin(), outputs.end(), is_static)) {
        return true;
      }
    }
    return false;
  } catch (const Ort::Exception& e) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, e.what());
    return true;  // Unreadable metadata cannot establish a static graph.
  }
}

Ort::Status ValidateArtifactSignatures(const OrtGraph* graph) {
  try {
    Ort::ConstGraph ort_graph(graph);
    std::unordered_map<std::string, qnn::shape::TensorFact> effective_inputs;
    std::unordered_set<std::string> unused_inputs;
    bool inputs_read = false;

    for (const Ort::ConstNode& node : ort_graph.GetNodes()) {
      if (node.GetOperatorType() != qnn::EPCONTEXT_OP) {
        continue;
      }
      const std::string encoded =
          OrtNodeAttrHelper(*static_cast<const OrtNode*>(node)).Get(qnn::SHAPE_CONTRACT, std::string{});
      qnn::shape::ShapeContract contract;
      if (encoded.empty() || !qnn::shape::DeserializeContract(encoded, contract).IsOK()) {
        continue;  // Legacy, or malformed (rejected by RestoreShapeContract during Compile).
      }
      if (!inputs_read) {
        for (const Ort::ConstValueInfo& input : ort_graph.GetInputs()) {
          if (!input.IsConstantInitializer()) {
            effective_inputs.emplace(input.GetName(), shape::TensorFact::FromValueInfo(input));
            if (input.GetConsumers().empty() && !input.IsGraphOutput()) {
              unused_inputs.insert(input.GetName());
            }
          }
        }
        inputs_read = true;
      }
      for (const qnn::shape::SignatureEntry& entry : contract.signature.inputs) {
        const std::string where = "[shape signature] EPContext " + node.GetName() + " input '" + entry.name + "'";
        auto it = effective_inputs.find(entry.name);
        RETURN_IF(it == effective_inputs.end(), (where + " is missing from the model inputs").c_str());
        const qnn::shape::TensorFact& fact = it->second;
        RETURN_IF(fact.dtype != entry.dtype, (where + " dtype does not match the compiled signature").c_str());
        if (!entry.rank_known) {
          RETURN_IF(unused_inputs.count(entry.name) == 0,
                    (where + " has no compiled rank and is not an unused input").c_str());
          continue;
        }
        RETURN_IF(!fact.rank_known || fact.dims.size() != entry.dims.size(),
                  (where + " rank does not match the compiled signature").c_str());
        for (size_t axis = 0; axis < entry.dims.size(); ++axis) {
          if (entry.dims[axis] < 0) {
            continue;  // Not fixed in the compiled input signature.
          }
          const qnn::shape::Dim& dim = fact.dims[axis];
          RETURN_IF(!dim.IsExact(),
                    (where + " axis " + std::to_string(axis) + " is " + dim.ToString() + ", but the compiled signature requires " +
                     std::to_string(entry.dims[axis]) + "; apply the same free-dimension override used at generation")
                        .c_str());
          RETURN_IF(dim.value != entry.dims[axis],
                    (where + " axis " + std::to_string(axis) + " is " + std::to_string(dim.value) +
                     ", but the compiled signature requires " + std::to_string(entry.dims[axis]))
                        .c_str());
        }
      }
    }
  } catch (const Ort::Exception& e) {
    return MAKE_EP_FAIL((std::string("[shape signature] failed to read context model inputs: ") + e.what()).c_str());
  }
  return Ort::Status();
}

namespace {

void LogShapeMismatches(const shape::InferenceContext& context, const std::string& where,
                        const Ort::Logger& logger) {
  // Disagreements keep the graph's declarations; report them once so they can be investigated.
  size_t mismatches = 0;
  std::string first_mismatch;
  for (const qnn::shape::InferenceDiagnostic& diag : context.Diagnostics()) {
    if (diag.severity == qnn::shape::InferenceSeverity::kMismatch && mismatches++ == 0) {
      first_mismatch = diag.value_or_node + ": " + diag.message;
    }
  }
  if (mismatches > 0) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                ("Shape inference kept " + std::to_string(mismatches) + " " + where +
                 " declaration(s) that disagree with inferred shapes, e.g. " + first_mismatch)
                    .c_str());
  }
}

}  // namespace

Ort::Status RestoreShapeContract(QnnModel& qnn_model, const OrtGraph& graph, const OrtNode& fused_node,
                                 const OrtNode& ep_context_node, const std::string& expected_graph_name,
                                 const std::string& expected_backend, const Ort::Logger& logger) {
  const std::unordered_map<std::string, std::string> name_overrides = qnn::ParseIoNameOverrides(&ep_context_node);
  std::vector<qnn::shape::IoContract> wrapper_inputs;
  std::vector<qnn::shape::IoContract> wrapper_outputs;
  RETURN_IF_ERROR(qnn::GetNodeIo(graph, fused_node, wrapper_inputs, wrapper_outputs));

  const std::string encoded = OrtNodeAttrHelper(ep_context_node).Get(qnn::SHAPE_CONTRACT, std::string{});
  if (encoded.empty()) {
    RETURN_IF(OrtNodeAttrHelper(ep_context_node).HasAttr(qnn::SHAPE_CONTRACT),
              "[shape artifact] empty shape contract");
    for (const auto* list : {&wrapper_inputs, &wrapper_outputs}) {
      for (const auto& io : *list) {
        RETURN_IF(!io.rank_known || io.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED ||
                      !std::all_of(io.dims.begin(), io.dims.end(), [](const shape::Dim& dim) { return dim.IsExact(); }),
                  ("[shape artifact] EPContext without a shape contract requires static I/O: " + io.name).c_str());
      }
    }
    qnn_model.ClearShapeContract();
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                ("EPContext node " + expected_graph_name + " has no shape contract; using the static path.")
                    .c_str());
    return Ort::Status();
  }
  qnn::shape::ShapeContract contract;
  RETURN_IF_ERROR(qnn::shape::DeserializeContract(encoded, contract));
  RETURN_IF(contract.graph_name != expected_graph_name,
            ("[shape artifact] contract belongs to graph '" + contract.graph_name + "', not '" + expected_graph_name + "'").c_str());
  RETURN_IF(contract.backend != expected_backend,
            ("[shape artifact] contract was generated for backend " + contract.backend + ", not " + expected_backend).c_str());
  RETURN_IF_ERROR(qnn::shape::BindToWrapper(contract, wrapper_inputs, wrapper_outputs));
  return qnn_model.AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kVerify, &name_overrides);
}

void QnnEpShape::ResetCompileState() {
  capability_context.reset();
  snapshot.reset();
  signature = {};
  standard_inference.reset();
}

void QnnEpShape::FinishCapability(bool has_accepted_partition) {
  if (has_accepted_partition) {
    capability_context.reset();  // Compile uses the owned snapshot, not this graph view.
  } else {
    ResetCompileState();
  }
}

void QnnEpShape::RefineCapabilityNodeUnits(std::vector<std::unique_ptr<OrtNodeUnit>>& node_units) const {
  if (capability_context) {
    for (auto& node_unit : node_units) {
      RefineNodeUnitShapes(*node_unit, *capability_context);
    }
  }
}

void QnnEpShape::BuildCapabilityShapeContext(const OrtApi& api, const OrtGraph* graph, const Ort::Logger& logger) {
  if (!HasNonStaticTensorMetadata(*graph, logger)) {
    ResetCompileState();
    return;
  }
  auto skip = [this, &logger](const std::string& reason) {
    // Unresolved facts are not an error: the graph is handled exactly as without inference.
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, ("Shape inference skipped: " + reason).c_str());
    ResetCompileState();
  };

  qnn::shape::ShapeInferenceGraph inference_graph;
  Ort::Status status = shape::ShapeInferenceGraph::BuildFromOrtGraph(api, *graph, kShapeMainScope, inference_graph);
  if (!status.IsOK()) {
    skip(status.GetErrorMessage());
    return;
  }

  if (!standard_inference) {
    standard_inference = std::make_unique<qnn::OrtShapeInference>(api);
  }
  auto context = std::make_unique<shape::InferenceContext>(registry, std::ref(*standard_inference));
  // Each capability view is rebuilt; layout/fusion changes cannot leave cached facts behind.
  status = context->Build(inference_graph);
  if (!status.IsOK()) {
    context.reset();
    skip(status.GetErrorMessage());
    return;
  }

  LogShapeMismatches(*context, "graph", logger);

  signature = DeriveCompileSignature(inference_graph, *context);
  snapshot = context->Snapshot();
  capability_context = std::move(context);
}

Ort::Status QnnEpShape::PreparePartitionShape(const OrtApi& api, const QnnModelContext& context, QnnBackendType backend,
                                              std::unique_ptr<shape::InferenceContext>& partition_context,
                                              std::optional<shape::ShapeContract>& contract) {
  if (!HasNonStaticTensorMetadata(context.ort_graph, context.logger)) {
    return Ort::Status();
  }
  if (!standard_inference) {
    standard_inference = std::make_unique<OrtShapeInference>(api);
  }
  partition_context = std::make_unique<shape::InferenceContext>(registry, std::ref(*standard_inference));
  contract.emplace();
  return BuildPartitionShapeContract(api, context.ort_graph, context.fused_node, *partition_context,
                                     *contract, backend, context.logger);
}

Ort::Status QnnEpShape::BuildPartitionShapeContract(const OrtApi& api, const OrtGraph& graph, const OrtNode& fused_node,
                                                    shape::InferenceContext& partition_context, shape::ShapeContract& contract,
                                                    QnnBackendType backend, const Ort::Logger& logger) {
  const std::string fused_node_name = Ort::ConstNode(&fused_node).GetName();

  std::vector<qnn::shape::IoContract> wrapper_inputs;
  std::vector<qnn::shape::IoContract> wrapper_outputs;
  RETURN_IF_ERROR(qnn::GetNodeIo(graph, fused_node, wrapper_inputs, wrapper_outputs));

  qnn::shape::ShapeInferenceGraph inference_graph;
  Ort::Status status = shape::ShapeInferenceGraph::BuildFromOrtGraph(api, graph, kShapeMainScope, inference_graph);
  if (status.IsOK()) {
    // Start from validated inherited full-graph facts, then recompute this partition's view.
    status = partition_context.Build(inference_graph, snapshot ? &*snapshot : nullptr);
    RETURN_IF(!status.IsOK(), ("[shape contract] accepted partition " + fused_node_name +
                               " failed revalidation: " + status.GetErrorMessage())
                                  .c_str());
    LogShapeMismatches(partition_context, "partition " + fused_node_name, logger);
    std::vector<qnn::shape::PartitionIo> inputs;
    std::vector<qnn::shape::PartitionIo> outputs;
    for (const auto& input : wrapper_inputs) {
      inputs.push_back({input.name, input.ort_index});
    }
    for (const auto& output : wrapper_outputs) {
      outputs.push_back({output.name, output.ort_index});
    }
    RETURN_IF_ERROR(qnn::shape::BuildPartitionContract(partition_context, inputs, outputs, contract));
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                ("Partition shape inference skipped, using exact fused-node metadata: " + status.GetErrorMessage())
                    .c_str());
    RETURN_IF_ERROR(qnn::MakeExactStaticShapeContract(wrapper_inputs, wrapper_outputs, contract));
  }

  contract.graph_name = fused_node_name;
  contract.backend = qnn::QnnBackendTypeToString(backend);
  contract.signature = signature;
  return Ort::Status();
}

std::vector<shape::PhysicalBinding> QnnModelShape::GetPhysicalBindings(
    const GraphInfo* graph_info, const std::unordered_map<std::string, std::string>* name_overrides) const {
  std::vector<shape::PhysicalBinding> bindings;
  if (!graph_info) {
    return bindings;
  }
  auto add = [&](const QnnTensorWrapper& tensor, bool is_input) {
    shape::PhysicalBinding binding = MakePhysicalBinding(tensor, is_input);
    if (const auto* name = utils::GetTensorNameOverride(binding.name, name_overrides)) {
      binding.name = *name;
    }
    bindings.push_back(std::move(binding));
  };
  for (const QnnTensorWrapper& tensor : graph_info->InputTensors()) {
    add(tensor, /*is_input=*/true);
  }
  for (const QnnTensorWrapper& tensor : graph_info->OutputTensors()) {
    add(tensor, /*is_input=*/false);
  }
  return bindings;
}

Ort::Status QnnModelShape::AttachShapeContract(shape::ShapeContract incoming, PhysicalBindingMode mode,
                                               const GraphInfo* graph_info, QnnBackendType backend,
                                               const std::unordered_map<std::string, std::string>* name_overrides) {
  RETURN_IF(mode == PhysicalBindingMode::kVerify && incoming.physical.empty(),
            "[shape artifact] contract has no physical bindings to verify");
  RETURN_IF(!graph_info, "Cannot attach a shape contract before the QNN graph exists.");
  RETURN_IF_ERROR(incoming.Validate());
  std::vector<shape::PhysicalBinding> current = GetPhysicalBindings(graph_info, name_overrides);
  auto validate_io = [&](const std::vector<shape::IoContract>& logical,
                         gsl::span<const QnnTensorWrapper> tensors, size_t offset) -> Ort::Status {
    const bool is_input = &logical == &incoming.inputs;
    const auto begin = current.begin() + offset;
    const auto end = begin + tensors.size();
    for (size_t i = 0; i < logical.size(); ++i) {
      const auto& io = logical[i];
      const auto* override_name = utils::GetTensorNameOverride(io.name, name_overrides);
      const std::string& binding_name = override_name != nullptr ? *override_name : io.name;
      auto it = std::find_if(begin, end, [&](const shape::PhysicalBinding& binding) {
        return binding.name == binding_name;
      });
      // Match SetGraphInputOutputInfo's legacy positional aliasing when no persisted name map is available.
      if (it == end && i < tensors.size() &&
          (name_overrides == nullptr || name_overrides->empty()) &&
          std::none_of(logical.begin(), logical.end(), [&](const shape::IoContract& entry) { return entry.name == (begin + i)->name; })) {
        it = begin + i;
      }
      // Finalized lowering may omit logical inputs (e.g. empty Concat operands or Gemm beta=0 C).
      // The physical section preserves that absence for AOT; Run still validates these inputs.
      if (it == end && is_input) {
        continue;
      }
      const std::string description = std::string(is_input ? "input " : "output ") + io.name;
      RETURN_IF(it == end, ("[shape artifact] no physical binding for logical " + description).c_str());

      // Validate already checked the range; conversion must not throw at the artifact boundary.
      std::vector<uint32_t> expected_dims;
      for (const shape::Dim& dim : io.dims) {
        expected_dims.push_back(static_cast<uint32_t>(dim.value));
      }
      if (expected_dims.empty()) {
        expected_dims.push_back(1);  // Same scalar normalization as the builders.
      }
      RETURN_IF_NOT((expected_dims == it->dims ||
                     (is_input && std::all_of(io.dims.begin(), io.dims.end(), [](const shape::Dim& dim) { return dim.IsExact(); }) &&
                      CanRemoveSingletonDims(expected_dims, it->dims))),
                    ("[shape artifact] logical shape does not match physical " + description).c_str());
      Qnn_DataType_t expected_dtype = QNN_DATATYPE_UNDEFINED;
      const auto& tensor = tensors[static_cast<size_t>(it - begin)];
      RETURN_IF_NOT(utils::OnnxDataTypeToQnnDataType(static_cast<ONNXTensorElementDataType>(io.dtype),
                                                     expected_dtype, tensor.GetQnnQuantParams().IsQuantized(),
                                                     backend) &&
                        static_cast<int32_t>(expected_dtype) == it->qnn_dtype,
                    ("[shape artifact] logical dtype does not match physical " + description).c_str());
    }
    return Ort::Status();
  };
  RETURN_IF_ERROR(validate_io(incoming.inputs, graph_info->InputTensors(), 0));
  RETURN_IF_ERROR(validate_io(incoming.outputs, graph_info->OutputTensors(), graph_info->NumInputTensors()));
  if (mode == PhysicalBindingMode::kCapture) {
    incoming.physical = std::move(current);
  } else {
    RETURN_IF_ERROR(shape::ValidatePhysicalBindings(incoming, current));
  }
  RETURN_IF_ERROR(incoming.Validate());
  output_shapes.clear();
  for (const shape::IoContract& output : incoming.outputs) {
    output_shapes.emplace(output.ort_index, shape::FixedShape(output.dims));
  }
  contract = std::move(incoming);
  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
