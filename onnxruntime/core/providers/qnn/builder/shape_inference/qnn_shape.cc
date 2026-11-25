// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// Copyright (c) Microsoft Corporation. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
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
}  // namespace

bool NeedsShapeHandling(const OrtGraph& graph) {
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
      if (!node.GetSubgraphs().empty()) {
        return true;
      }
      const auto inputs = node.GetInputs();
      const auto outputs = node.GetOutputs();
      if (!std::all_of(inputs.begin(), inputs.end(), is_static) ||
          !std::all_of(outputs.begin(), outputs.end(), is_static)) {
        return true;
      }
      const auto domain = node.GetDomain();
      if (!domain.empty() && domain != "ai.onnx") {
        continue;
      }
      const auto op = node.GetOperatorType();
      if (op == "NonZero" || op == "NonMaxSuppression" || op == "Compress") {
        return true;
      }
      // These operators derive extents from tensor contents, not just tensor dimensions.
      const bool all_controls = op == "Range" || op == "ConstantOfShape";
      if (all_controls || op == "Reshape" || op == "Expand" || op == "Tile" || op == "TopK" ||
          op == "Resize" || op == "Slice" || op == "Split" || op == "OneHot" || op == "Pad") {
        for (size_t i = all_controls ? 0 : 1; i < inputs.size(); ++i) {
          if ((op == "Resize" && i == 1) || ((op == "OneHot" || op == "Pad") && i == 2)) {
            continue;  // ROI/fill/value inputs do not determine the output shape.
          }
          if (static_cast<const OrtValueInfo*>(inputs[i]) != nullptr && !inputs[i].IsConstantInitializer()) {
            return true;
          }
        }
      }
    }
    return false;
  } catch (const Ort::Exception&) {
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
            effective_inputs.emplace(input.GetName(), qnn::ShapeFactFromValueInfo(input));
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
        RETURN_IF(!io.rank_known || io.dtype == shape::kDtypeUndefined ||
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
  RETURN_IF_ERROR(qnn::ToOrtStatus(qnn::shape::DeserializeContract(encoded, contract)));
  RETURN_IF(contract.graph_name != expected_graph_name,
            ("[shape artifact] contract belongs to graph '" + contract.graph_name + "', not '" + expected_graph_name + "'").c_str());
  RETURN_IF(contract.backend != expected_backend,
            ("[shape artifact] contract was generated for backend " + contract.backend + ", not " + expected_backend).c_str());
  RETURN_IF_ERROR(qnn::ToOrtStatus(qnn::shape::BindToWrapper(contract, wrapper_inputs, wrapper_outputs)));
  return qnn_model.AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kVerify, &name_overrides);
}

void QnnEpShape::BuildCapabilityShapeContext(const OrtApi& api, const OrtGraph* graph, const Ort::Logger& logger) {
  requires_shape_handling = NeedsShapeHandling(*graph);
  if (!requires_shape_handling) {
    capability_context.reset();
    snapshot.reset();
    signature = {};
    standard_inference.reset();
    return;
  }
  auto skip = [this, &logger](const std::string& reason) {
    // Unresolved facts are not an error: the graph is handled exactly as without inference.
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, ("Shape inference skipped: " + reason).c_str());
    capability_context.reset();
    snapshot.reset();
    signature = {};
  };

  qnn::shape::InferenceGraph inference_graph;
  Ort::Status status = qnn::BuildShapeInferenceGraph(api, *graph, qnn::kShapeMainScope, inference_graph);
  if (!status.IsOK()) {
    skip(status.GetErrorMessage());
    return;
  }

  if (!standard_inference) {
    standard_inference = std::make_unique<qnn::OrtShapeInference>(api);
  }
  auto context = std::make_unique<qnn::shape::InferenceContext>(registry,
                                                                standard_inference->CompileInference());
  // Each capability view is rebuilt; layout/fusion changes cannot leave cached facts behind.
  if (!context->Build(inference_graph)) {
    skip(context->ConflictSummary());
    return;
  }

  qnn::LogShapeMismatches(*context, "graph", logger);

  signature = qnn::shape::DeriveCompileSignature(inference_graph, *context);
  snapshot = context->Snapshot();
  capability_context = std::move(context);
}

Ort::Status QnnEpShape::BuildPartitionShapeContract(const OrtApi& api, const OrtGraph& graph, const OrtNode& fused_node,
                                                    shape::InferenceContext& partition_context, shape::ShapeContract& contract,
                                                    QnnBackendType backend, const Ort::Logger& logger) {
  const std::string fused_node_name = Ort::ConstNode(&fused_node).GetName();

  std::vector<qnn::shape::IoContract> wrapper_inputs;
  std::vector<qnn::shape::IoContract> wrapper_outputs;
  RETURN_IF_ERROR(qnn::GetNodeIo(graph, fused_node, wrapper_inputs, wrapper_outputs));

  qnn::shape::InferenceGraph inference_graph;
  Ort::Status status = qnn::BuildShapeInferenceGraph(api, graph, qnn::kShapeMainScope, inference_graph);
  if (status.IsOK()) {
    // Start from validated inherited full-graph facts, then recompute this partition's view.
    const bool ok = partition_context.Build(inference_graph, snapshot ? &*snapshot : nullptr);
    RETURN_IF(!ok, ("[shape contract] accepted partition " + fused_node_name +
                    " failed revalidation: " + partition_context.ConflictSummary())
                       .c_str());
    qnn::LogShapeMismatches(partition_context, "partition " + fused_node_name, logger);
    std::vector<qnn::shape::PartitionIo> inputs;
    std::vector<qnn::shape::PartitionIo> outputs;
    for (const auto& input : wrapper_inputs) {
      inputs.push_back({input.name, input.ort_index});
    }
    for (const auto& output : wrapper_outputs) {
      outputs.push_back({output.name, output.ort_index});
    }
    RETURN_IF_ERROR(qnn::ToOrtStatus(qnn::shape::BuildPartitionContract(partition_context, inputs, outputs, contract)));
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
    if (name_overrides != nullptr) {
      auto it = name_overrides->find(binding.name);
      if (it != name_overrides->end()) {
        binding.name = it->second;
      }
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
  RETURN_IF_ERROR(ToOrtStatus(incoming.Validate()));
  std::vector<shape::PhysicalBinding> current = GetPhysicalBindings(graph_info, name_overrides);
  auto validate_io = [&](const std::vector<shape::IoContract>& logical,
                         gsl::span<const QnnTensorWrapper> tensors, size_t offset) -> Ort::Status {
    const bool is_input = &logical == &incoming.inputs;
    const auto begin = current.begin() + offset;
    const auto end = begin + tensors.size();
    for (size_t i = 0; i < logical.size(); ++i) {
      const auto& io = logical[i];
      std::string binding_name = io.name;
      if (name_overrides != nullptr) {
        auto name = name_overrides->find(binding_name);
        if (name != name_overrides->end()) {
          binding_name = name->second;
        }
      }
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

      // FixedShape uses capacity only for a proven bounded dimension; scalar normalization is shared with builders.
      std::vector<uint32_t> expected_dims;
      RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(shape::FixedShape(io.dims), expected_dims) &&
                        (expected_dims == it->dims ||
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
    RETURN_IF_ERROR(ToOrtStatus(shape::ValidatePhysicalBindings(incoming, current)));
  }
  RETURN_IF_ERROR(ToOrtStatus(incoming.Validate()));
  output_shapes.clear();
  for (const shape::IoContract& output : incoming.outputs) {
    output_shapes.emplace(output.ort_index, shape::FixedShape(output.dims));
  }
  contract = std::move(incoming);
  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
