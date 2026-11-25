// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/qnn/builder/qnn_model.h"
#ifdef USE_QAIRT_API
#include "core/providers/qnn/runtime/qairt/qairt_profiling_manager.h"
#endif

#include <iostream>
#include <fstream>
#include <gsl/gsl>
#include <thread>

#include "HTP/QnnHtpGraph.h"
#include "QnnOpDef.h"
#include "nlohmann/json.hpp"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/op_tracing/qnn_op_tracing.h"
#include "core/providers/qnn/builder/qdq_node_group_selector.h"
#include "core/providers/qnn/builder/qnn_configs_helper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_profile_serializer.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/qnn_allocator.h"
#include "core/providers/qnn/qnn_ep_profiler.h"
#include "core/providers/qnn/shared_context.h"
#ifdef _WIN32
#include "core/providers/qnn/qnn_external_resource_importer.h"
#endif

namespace onnxruntime {
namespace qnn {

namespace {

bool IsQnnSsrError(Qnn_ErrorHandle_t status) {
  const auto error_code = QNN_GET_ERROR_CODE(status);
  return error_code == QNN_COMMON_ERROR_SYSTEM_COMMUNICATION ||
         error_code == QNN_COMMON_ERROR_SYSTEM_COMMUNICATION_FATAL;
}

Ort::Status LogUnrecoverableSsrError(const Ort::Logger& logger, const std::string& error_message) {
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, error_message.c_str());
  return Ort::Status(error_message.c_str(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
}

// Resolves the correct I/O order for a QNN fused subgraph, preferring ONNX declaration order.
// For each ONNX-declared name, tries `tensor_name_overrides_reversed` first (handles renames),
// then a direct match. Fallback to fused_order if any name is unresolvable. Appends partition-
// boundary entries not in the ONNX declaration.
std::vector<std::string> ResolveGraphInputOutputOrder(
    const std::vector<std::string>* onnx_names,
    const std::unordered_set<std::string>& fused_names,
    const std::vector<std::string>& fused_order,
    const std::unordered_map<std::string, std::string>& tensor_name_overrides_reversed) {
  if (!onnx_names) {
    return fused_order;
  }

  std::vector<std::string> resolved_onnx_order;
  resolved_onnx_order.reserve(onnx_names->size());

  for (const auto& onnx_name : *onnx_names) {
    auto it = tensor_name_overrides_reversed.find(onnx_name);
    if (it != tensor_name_overrides_reversed.end() && fused_names.count(it->second)) {
      resolved_onnx_order.push_back(it->second);
    } else if (fused_names.count(onnx_name)) {
      resolved_onnx_order.push_back(onnx_name);
    } else {
      return fused_order;  // Unresolvable; fall back to complete fused order.
    }
  }

  // Append partition-boundary entries absent from ONNX-declared names.
  std::unordered_set<std::string> already_added(resolved_onnx_order.begin(), resolved_onnx_order.end());
  for (const auto& name : fused_order) {
    if (!already_added.count(name)) {
      resolved_onnx_order.push_back(name);
    }
  }
  return resolved_onnx_order;
}

}  // namespace

bool QnnModel::GetGraphInfoFromModel(QnnModelWrapper& model_wrapper, const Ort::Logger& /* logger */) {
  bool rt = true;

  const bool is_qnn_runtime = backend_manager_->GetRuntimeKind() == BackendRuntimeKind::Qnn;
  const auto graph = is_qnn_runtime ? QnnGraph().Graph() : nullptr;
  const auto context = is_qnn_runtime ? QnnGraph().Context() : nullptr;
  graph_info_ = std::make_unique<GraphInfo>(graph,
                                            model_wrapper.GetQnnGraphName(),
                                            context,
                                            std::move(model_wrapper.GetGraphInputTensorWrappers()),
                                            std::move(model_wrapper.GetGraphOutputTensorWrappers()));

  return rt;
}

Ort::Status QnnModel::SetGraphInputOutputInfo(const QnnModelContext& context) {
  const OrtGraph& ort_graph = context.ort_graph;

  graph_inputs_.Clear();
  graph_outputs_.Clear();

  Ort::ConstNode fused_node{&context.fused_node};
  std::vector<Ort::ConstValueInfo> input_defs = fused_node.GetInputs();

  // Collect non-initializer inputs
  std::unordered_set<std::string> fused_input_names;
  std::vector<std::string> fused_input_order;
  for (const auto& input : input_defs) {
    std::string name = input.GetName();
    if (!IsConstantInitializer(ort_graph, name)) {
      fused_input_names.insert(name);
      fused_input_order.push_back(name);
    }
  }

  unbound_graph_inputs_.clear();
  if (context.unconsumed_inputs != nullptr) {
    for (const auto& unconsumed : *context.unconsumed_inputs) {
      if (fused_input_names.insert(unconsumed.name).second) {
        fused_input_order.push_back(unconsumed.name);
        unbound_graph_inputs_.push_back(unconsumed);
      }
    }
  }

  std::unordered_map<std::string, std::string> tensor_name_overrides_reversed;
  if (context.tensor_name_overrides) {
    for (const auto& [internal, onnx] : *context.tensor_name_overrides) {
      tensor_name_overrides_reversed[onnx] = internal;
    }
  }

  const std::vector<std::string> input_order = ResolveGraphInputOutputOrder(
      context.onnx_input_names, fused_input_names, fused_input_order, tensor_name_overrides_reversed);
  const shape::ShapeContract* contract = context.shape_contract != nullptr ? context.shape_contract : GetShapeContract();

  for (size_t idx = 0; idx < input_order.size(); ++idx) {
    const auto& name = input_order[idx];
    ORT_CXX_LOG(context.logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("input " + std::to_string(idx) + " " + name).c_str());
    graph_inputs_.indices.emplace(name, idx);
    graph_inputs_.names.push_back(name);
  }

  for (size_t i = 0; i < input_defs.size(); ++i) {
    const auto& value_info = input_defs[i];
    std::string name = value_info.GetName();
    if (IsConstantInitializer(ort_graph, name)) {
      continue;
    }

    auto shape_info = value_info.TypeInfo().GetTensorTypeAndShapeInfo();
    ONNXTensorElementDataType elem_type = shape_info.GetElementType();
    std::vector<int64_t> shape = shape_info.GetShape();

    const bool validate_rank = context.shape_context != nullptr || contract != nullptr;
    bool rank_known = !validate_rank || shape_info.HasShape();
    if (context.shape_context != nullptr) {
      const shape::TensorFact* fact = context.shape_context->GetFact(name);
      if (fact != nullptr && fact->HasExactShape()) {
        shape = *fact->ExactShape();
        rank_known = true;
      }
    }
    // The shared contract-free path keeps its legacy scalar handling.
    RETURN_IF_NOT(rank_known, ("Input rank is unresolved: " + name).c_str());

    for (const auto& s : shape) {
      RETURN_IF(s < 0, ("Dynamic shape is not supported yet, for input: " + name).c_str());
    }

    graph_inputs_.tensors.emplace(std::piecewise_construct,
                                  std::forward_as_tuple(name),
                                  std::forward_as_tuple(i, static_cast<int32_t>(elem_type), std::move(shape)));
  }

  std::vector<Ort::ConstValueInfo> output_defs = fused_node.GetOutputs();

  std::unordered_set<std::string> fused_output_names;
  std::vector<std::string> fused_output_order;
  for (const auto& output : output_defs) {
    std::string name = output.GetName();
    fused_output_names.insert(name);
    fused_output_order.push_back(name);
  }

  const std::vector<std::string> output_order = ResolveGraphInputOutputOrder(
      context.onnx_output_names, fused_output_names, fused_output_order, tensor_name_overrides_reversed);

  for (size_t idx = 0; idx < output_order.size(); ++idx) {
    const auto& name = output_order[idx];
    ORT_CXX_LOG(context.logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("output " + std::to_string(idx) + " " + name).c_str());
    graph_outputs_.indices.emplace(name, idx);
    graph_outputs_.names.push_back(name);
  }

  for (size_t i = 0; i < output_defs.size(); ++i) {
    const auto& value_info = output_defs[i];
    std::string name = value_info.GetName();

    auto shape_info = value_info.TypeInfo().GetTensorTypeAndShapeInfo();
    ONNXTensorElementDataType elem_type = shape_info.GetElementType();
    std::vector<int64_t> shape = shape_info.GetShape();

    const bool declared_static = shape_info.HasShape() &&
                                 std::all_of(shape.begin(), shape.end(), [](int64_t s) { return s >= 0; });
    if (!declared_static && contract != nullptr) {
      // A capacity-backed output publishes its compiled capacity, not the declared dynamic shape.
      auto it = std::find_if(contract->outputs.begin(), contract->outputs.end(),
                             [&name](const shape::IoContract& io) { return io.name == name; });
      if (it != contract->outputs.end()) {
        shape = shape::FixedShape(it->dims);
        if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
          elem_type = static_cast<ONNXTensorElementDataType>(it->dtype);
        }
      }
    }
    for (const auto& s : shape) {
      RETURN_IF(s < 0, ("Dynamic shape is not supported yet, for output: " + name).c_str());
    }

    graph_outputs_.tensors.emplace(std::piecewise_construct,
                                   std::forward_as_tuple(name),
                                   std::forward_as_tuple(i, static_cast<int32_t>(elem_type), std::move(shape)));
  }

  // QNN tensors deserialized from the context binary may carry overridden names (produced by
  // offload_graph_io_quantization) that differ from the fused-node I/O names. Alias each QNN name
  // onto the correct fused-node entry so GetOutputIndex resolves to the right ORT index/type.
  if (graph_info_) {
    auto alias_entry = [](GraphInputOutputInfo& io_info,
                          const std::string& qnn_name,
                          const std::string& fused_name) {
      if (qnn_name == fused_name || io_info.indices.find(qnn_name) != io_info.indices.end()) {
        return;
      }
      auto idx_it = io_info.indices.find(fused_name);
      if (idx_it != io_info.indices.end()) {
        io_info.indices.emplace(qnn_name, idx_it->second);
      }
      auto tensor_it = io_info.tensors.find(fused_name);
      if (tensor_it != io_info.tensors.end()) {
        const OnnxTensorInfo& info = tensor_it->second;
        io_info.tensors.emplace(std::piecewise_construct,
                                std::forward_as_tuple(qnn_name),
                                std::forward_as_tuple(info.index_, info.data_type_,
                                                      std::vector<int64_t>(info.shape_)));
      }
    };

    if (context.tensor_name_overrides && !context.tensor_name_overrides->empty()) {
      // Preferred: resolve by the persisted map (order-independent).
      // The bin tensor name is the `external` (e.g. "sep_cls_score"); the fused-node edge is
      // the `internal` (e.g. "sep_cls_score_QuantizeLinear_Output").
      auto alias_by_name = [&](GraphInputOutputInfo& io_info,
                               const std::vector<QnnTensorWrapper>& qnn_tensors) {
        std::unordered_set<std::string> qnn_names;
        for (const auto& t : qnn_tensors) {
          qnn_names.insert(t.GetName());
        }
        for (const std::string& name : io_info.names) {
          const auto* override_name = utils::GetTensorNameOverride(name, context.tensor_name_overrides);
          const std::string& qnn_name = override_name != nullptr ? *override_name : name;
          if (qnn_names.count(qnn_name)) {
            alias_entry(io_info, qnn_name, name);
          }
        }
      };
      alias_by_name(graph_inputs_, graph_info_->InputTensors());
      alias_by_name(graph_outputs_, graph_info_->OutputTensors());
    } else {
      // Legacy fallback for context binaries generated before the io_name_overrides attribute
      // existed. Pairs by position, which is unreliable when QNN reorders graph I/O outputs.
      auto alias_by_position = [&](GraphInputOutputInfo& io_info,
                                   const std::vector<QnnTensorWrapper>& qnn_tensors,
                                   const std::vector<std::string>& fused_order) {
        bool any_alias = false;
        for (size_t i = 0; i < qnn_tensors.size() && i < fused_order.size(); ++i) {
          const std::string& qnn_name = qnn_tensors[i].GetName();
          if (qnn_name != fused_order[i] && io_info.indices.find(qnn_name) == io_info.indices.end()) {
            alias_entry(io_info, qnn_name, fused_order[i]);
            any_alias = true;
          }
        }
        return any_alias;
      };
      bool aliased = alias_by_position(graph_inputs_, graph_info_->InputTensors(), fused_input_order);
      aliased |= alias_by_position(graph_outputs_, graph_info_->OutputTensors(), fused_output_order);
      if (aliased) {
        ORT_CXX_LOG(context.logger, ORT_LOGGING_LEVEL_WARNING,
                    "QNN context binary has renamed graph I/O but no io_name_overrides attribute; "
                    "falling back to positional name aliasing, which may misbind reordered I/O. "
                    "Regenerate the context model with the current EP to embed the name mapping.");
      }
    }
  }

  return Ort::Status();
}

const OrtNodeUnit& QnnModel::GetNodeUnit(const OrtNode* node,
                                         const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_unit_map) const {
  const auto node_unit_it = node_unit_map.find(node);
  if (node_unit_it == node_unit_map.end()) {
    ORT_CXX_API_THROW("Node does not have corresponding OrtNode.", ORT_EP_FAIL);
  }
  return *node_unit_it->second;
}

Ort::Status QnnModel::ComposeGraph(const QnnModelContext& context) {
  utils::UniqueNameGenerator().Reset();

  RETURN_IF(context.onnx_input_names == nullptr, "onnx_input_names is required for ComposeGraph");
  RETURN_IF(context.onnx_output_names == nullptr, "onnx_output_names is required for ComposeGraph");
  RETURN_IF(context.model_settings == nullptr, "model_settings is required for ComposeGraph");

  const OrtGraph& ort_graph = context.ort_graph;
  const OrtNode& fused_node = context.fused_node;
  const Ort::Logger& logger = context.logger;

  ORT_CXX_LOG(logger,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("ComposeGraph Graph name: " + Ort::ConstGraph(&ort_graph).GetName()).c_str());

  // Holder for the OrtNodes in the graph, this will guarantee the OrtNodes is
  // valid throughout the lifetime of the ModelBuilder
  std::vector<std::unique_ptr<OrtNodeUnit>> node_unit_holder;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map;
  // GetQDQNodeUnits
  std::tie(node_unit_holder, node_unit_map) = GetAllOrtNodeUnits(api_ptrs_.ort_api, &ort_graph, logger);
  if (context.shape_context != nullptr) {
    for (auto& node_unit : node_unit_holder) {
      RefineNodeUnitShapes(*node_unit, *context.shape_context);
    }
  }

  // This name must be same with the EPContext node name
  const auto& graph_name = Ort::ConstNode(&fused_node).GetName();
  RETURN_IF_ERROR(SetGraphInputOutputInfo(context));

  // Framework op trace: create collector before QnnModelWrapper so it can be
  // passed at construction time. nullptr when tracing is disabled.
  std::unique_ptr<OpTraceCollector> trace_collector;
  if (context.op_trace_output) {
    trace_collector = std::make_unique<OpTraceCollector>();
  }

  QnnModelWrapper qnn_model_wrapper = QnnModelWrapper(ort_graph,
                                                      api_ptrs_,
                                                      logger,
                                                      *backend_manager_,
                                                      graph_inputs_,
                                                      graph_outputs_,
                                                      *context.model_settings,
                                                      context.tensor_name_overrides,
                                                      trace_collector.get(),
                                                      /*is_post_layout_transform=*/true,
                                                      context.shape_context);

  for (const auto& unbound : unbound_graph_inputs_) {
    const std::string& unconsumed = unbound.name;
    Qnn_DataType_t qnn_data_type = QNN_DATATYPE_UNDEFINED;
    RETURN_IF_ERROR(utils::GetQnnDataType(/*is_quantized_tensor=*/false,
                                          unbound.data_type,
                                          qnn_data_type,
                                          qnn_backend_manager_->GetQnnBackendType()));
    std::vector<uint32_t> qnn_shape;
    RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(std::optional<std::vector<int64_t>>(unbound.shape), qnn_shape),
                  ("Unsupported shape for unconsumed graph input: " + unconsumed).c_str());
    std::vector<uint32_t> sink_shape = qnn_shape;
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(QnnTensorWrapper(unconsumed,
                                                                      QNN_TENSOR_TYPE_APP_WRITE,
                                                                      qnn_data_type,
                                                                      QnnQuantParamsWrapper(),
                                                                      std::move(qnn_shape))),
                  ("Failed to add unconsumed graph input: " + unconsumed).c_str());
    // QnnIr crashes on a graph input with no consumer; a Cast with an unread output gives it one.
    RETURN_IF_ERROR(qnn_model_wrapper.AddCastNode(unconsumed + "_unconsumed_sink",
                                                  unconsumed,
                                                  unconsumed + "_unconsumed_sink_out",
                                                  QNN_TENSOR_TYPE_NATIVE,
                                                  qnn_data_type,
                                                  QnnQuantParamsWrapper(),
                                                  std::move(sink_shape),
                                                  /*do_op_validation=*/false));
  }

  qnn::profile::ProfilingInfo profiling_info;
  QnnProfilingScope profiling_scope;
  Qnn_ContextHandle_t graph_context = nullptr;
#ifdef USE_QAIRT_API
  QairtProfilingManager::Scope qairt_scope;
  if (qairt_backend_manager_) {
    QnnEpProfiler* profiler = nullptr;
#if QNN_ORT_EP_PROFILING_API_ENABLED
    profiler = QnnEpProfiler::Current();
#endif
    RETURN_IF_ERROR(qairt_profiler_->Begin(qairt_scope, graph_name, OrtProfilingOperation::COMPOSE, profiler));
  } else
#endif
  {
    RETURN_IF_ERROR(qnn_backend_manager_->GetProfilingManager().CreateSetupProfilingScope(
        profiling_info,
        graph_name,
        OrtProfilingOperation::COMPOSE,
        ProfilingMethodType::COMPOSE_GRAPHS,
        profiling_scope));

    graph_context = qnn_backend_manager_->GetQnnContext();
  }
  const bool rt = qnn_model_wrapper.CreateQnnGraph(*graph_emitter_, graph_context, graph_name, context.graph_configs);

  RETURN_IF_NOT(rt, "Failed to initialize qnn_model_wrapper.");

  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> qnn_node_groups;
  qnn_node_groups.reserve(node_unit_holder.size());

  RETURN_IF_ERROR(qnn::GetQnnNodeGroups(qnn_node_groups, qnn_model_wrapper, node_unit_map,
                                        node_unit_holder.size(), logger));

  for (const std::unique_ptr<qnn::IQnnNodeGroup>& qnn_node_group : qnn_node_groups) {
    NodeGroupGuard guard(trace_collector.get(), qnn_node_group.get());

    Ort::Status status = qnn_node_group->AddToModelBuilder(qnn_model_wrapper, logger);

    if (!status.IsOK()) {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_ERROR,
                  ("[QNN EP] Failed to add supported node to QNN graph during EP's compile call: " +
                   status.GetErrorMessage())
                      .c_str());
      return status;
    }
  }

  const bool build_json_graph = !context.json_qnn_graph_path.empty();
  RETURN_IF_NOT(qnn_model_wrapper.ComposeQnnGraph(build_json_graph), "Failed to compose Qnn graph.");

#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    RETURN_IF_ERROR(qairt_profiler_->Complete(qairt_scope));
  } else
#endif
  {
    profiling_scope.Complete(profiling_info);

    // Drain after the complete QNN graph composition so both provider CSV and ORT session
    // profiling include the graph-add and graph-compose QAIRT events.
    if (!profiling_info.graph_name.empty()) {
      RETURN_IF_ERROR(qnn_backend_manager_->GetProfilingManager().ExtractBackendProfilingInfo(profiling_info, logger));
    }
  }

  // Collect framework op trace after graph composition
  if (trace_collector) {
    OpTraceLookup per_graph_lookup;
    trace_collector->Finalize(graph_name, qnn_model_wrapper, *context.op_trace_output, per_graph_lookup);
    // Hand the per-graph lookup off to the profiling manager, which owns the
    // session-wide lookup that extraction reads from.
#ifdef USE_QAIRT_API
    if (qairt_backend_manager_) {
      qairt_profiler_->MergeOpTraceLookup(std::move(per_graph_lookup));
    } else
#endif
    {
      qnn_backend_manager_->GetProfilingManager().MergeOpTraceLookup(std::move(per_graph_lookup));
    }
  }

  LogTensorDetails(qnn_model_wrapper, graph_name, context.json_qnn_graph_path, logger);

  if (build_json_graph) {
    const nlohmann::json& json_graph = qnn_model_wrapper.GetQnnJSONGraph();
    std::ofstream ofs(context.json_qnn_graph_path);

    if (ofs.is_open()) {
      ofs << json_graph.dump();
      ofs.close();
    } else {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_WARNING,
                  ("Could not open JSON graph file: " + context.json_qnn_graph_path).c_str());
    }
  }

  RETURN_IF_NOT(GetGraphInfoFromModel(qnn_model_wrapper, logger), "GetGraphInfoFromModel failed.");
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "GetGraphInfoFromModel completed.");
  return Ort::Status();
}

Ort::Status QnnModel::AttachShapeContract(shape::ShapeContract contract, PhysicalBindingMode mode,
                                          const std::unordered_map<std::string, std::string>* name_overrides) {
  return shape_.AttachShapeContract(std::move(contract), mode, graph_info_.get(),
                                    backend_manager_->GetBackendType(), name_overrides);
}

Ort::Status QnnModel::FinalizeGraphs(const Ort::Logger& logger) {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    return FinalizeQairtGraph(logger);
  }
#endif

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "FinalizeGraphs started.");

  qnn::profile::ProfilingInfo profiling_info;
  QnnProfilingScope profiling_scope;
  // When finalization runs on a worker thread (i.e., parallel finalization), it has
  // no initialization-thread TLS ORT profiler scope. ORT-only profiling therefore
  // leaves `graph_name` empty and skips extraction. With a CSV/ETW sink, the same work
  // remains provider-output-only and is never attributed to ORT JSON.
  RETURN_IF_ERROR(qnn_backend_manager_->GetProfilingManager().CreateSetupProfilingScope(
      profiling_info,
      graph_info_->Name(),
      OrtProfilingOperation::FINALIZE,
      ProfilingMethodType::FINALIZE,
      profiling_scope));

  const QnnGraphProfile graph_profile(profiling_scope.Handle());
  Ort::Status finalize_status = graph_emitter_->Finalize(&graph_profile);

  profiling_scope.Complete(profiling_info);

  if (!finalize_status.IsOK()) {
    return finalize_status;
  }

  // NOTE: This function returns immediately when profiling is disabled.
  // Extracting profiling data can be expensive, but it is typically only enabled for debugging purposes
  // and not in production. We can improve synchronization for event profiling if it becomes an issue.
  if (!profiling_info.graph_name.empty()) {
    RETURN_IF_ERROR(qnn_backend_manager_->GetProfilingManager().ExtractBackendProfilingInfo(profiling_info, logger));
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "FinalizeGraphs completed.");
  return Ort::Status();
}

Ort::Status QnnModel::SetupQnnInputOutput(const Ort::Logger& logger) {
  ORT_CXX_LOG(logger,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("Setting up QNN input/output for graph: " + graph_info_->Name()).c_str());

  auto result = SetupTensors(qnn_input_infos_, graph_info_->InputTensors());

  if (!result.IsOK()) {
    const std::string message = "Failed to setup QNN input tensors for graph: " + graph_info_->Name() + ". " +
                                result.GetErrorMessage();
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
    return MAKE_EP_FAIL(message.c_str());
  }

  result = SetupTensors(qnn_output_infos_, graph_info_->OutputTensors(), false);
  if (!result.IsOK()) {
    const std::string message = "Failed to setup QNN output tensors for graph: " + graph_info_->Name() + ". " +
                                result.GetErrorMessage();
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
    return MAKE_EP_FAIL(message.c_str());
  }

  return Ort::Status();
}

Ort::Status QnnModel::ApplyRuntimeGraphConfigs(const HtpGraphConfigs_t& configs,
                                               const Ort::Logger& logger) {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    return MAKE_EP_FAIL("QAIRT runtime graph configuration is not implemented.");
  }
#endif

  // Caches configs for re-application after an SSR event re-retrieves the graph handle.
  // Each call overwrites runtime_graph_configs_; RecoverFromSSR always re-applies the most
  // recently cached value. Normal usage calls this once at session creation, but correctness
  // does not depend on that.
  runtime_graph_configs_ = configs;

  if (qnn_backend_type_ != QnnBackendType::HTP || graph_info_ == nullptr) {
    return Ort::Status();
  }

  // Build the runtime-settable subset of graph configs using the same builder pattern as
  // QnnEp::InitQnnHtpGraphConfigs. Only add options confirmed settable on a finalized graph;
  // a compile-time-only option here would come back as QNN_GRAPH_ERROR_GRAPH_FINALIZED.
  QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);

#ifdef QNN_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE
  if (configs.enable_htp_fp16_clamp_overflow) {
    gsl::not_null<QnnHtpGraph_CustomConfig_t*> cc = builder.PushCustomConfig();
    cc->option = QNN_HTP_GRAPH_CONFIG_OPTION_FP16_CLAMP_OVERFLOW;
    cc->fp16ClampOverflow = true;
    gsl::not_null<QnnGraph_Config_t*> gc = builder.PushConfig();
    gc->option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    gc->customConfig = cc;
  }
  // NOTE: future runtime-settable options append their own guarded block here.
#endif

  const QnnGraph_Config_t** graph_configs = builder.GetQnnConfigs();
  if (graph_configs == nullptr) {
    return Ort::Status();  // Nothing runtime-applicable was requested.
  }

  const Ort::Status set_config_status = QnnGraph().SetConfig(graph_configs);
  if (!set_config_status.IsOK()) {
    // QNN_GRAPH_ERROR_GRAPH_FINALIZED here means an option in the set is not runtime-settable
    // on this SDK and must move back to compile-time wiring in InitQnnHtpGraphConfigs.
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, set_config_status.GetErrorMessage().c_str());
    return MAKE_EP_FAIL(set_config_status.GetErrorMessage().c_str());
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
              ("Applied runtime graph configs for graph: " + graph_info_->Name()).c_str());
  return Ort::Status();
}

Ort::Status QnnModel::BindQnnTensorMemoryToOrtValueMemory(const Ort::Logger& logger,
                                                          const OrtMemoryInfo* ort_value_memory_info,
                                                          void* ort_value_data,
                                                          uint32_t ort_value_data_size,
                                                          Qnn_ContextHandle_t qnn_context,
                                                          Qnn_Tensor_t& qnn_tensor) {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    OrtMemoryInfoDeviceType device;
    api_ptrs_.ort_api.MemoryInfoGetDeviceType(ort_value_memory_info, &device);
    RETURN_IF(device != OrtMemoryInfoDeviceType_CPU, "QAIRT registered/imported-memory binding is not implemented.");
    SetQnnTensorMemType(qnn_tensor, QNN_TENSORMEMTYPE_RAW);
    SetQnnTensorClientBuf(qnn_tensor, ort_value_data, ort_value_data_size);
    return Ort::Status();
  }
#endif
  // either set qnn_tensor memHandle or clientBuf
  OrtMemoryInfoDeviceType ort_value_memory_info_device_type;
  api_ptrs_.ort_api.MemoryInfoGetDeviceType(ort_value_memory_info, &ort_value_memory_info_device_type);
  OrtDeviceMemoryType ort_value_memory_info_device_memory_type =
      api_ptrs_.ort_api.MemoryInfoGetDeviceMemType(ort_value_memory_info);
  const bool uses_shared_memory =
      ort_value_memory_info_device_type == OrtMemoryInfoDeviceType_CPU &&
      ort_value_memory_info_device_memory_type == OrtDeviceMemoryType_HOST_ACCESSIBLE;
  const bool uses_imported_memory =
      ort_value_memory_info_device_type == OrtMemoryInfoDeviceType_GPU &&
      ort_value_memory_info_device_memory_type == OrtDeviceMemoryType_DEFAULT;
  const QnnAllocatorType qnn_allocator_type = qnn_backend_manager_->GetQnnAllocatorType();
  bool has_matching_shared_allocation = false;
  if (IsHtpSharedMemoryAllocator(qnn_allocator_type)) {
    has_matching_shared_allocation = HtpSharedMemoryAllocator::IsAllocationTracked(ort_value_data);
  }
#ifdef _WIN32
  else if (IsDx12SharedMemoryAllocator(qnn_allocator_type)) {
    has_matching_shared_allocation = Dx12SharedMemoryAllocator::IsAllocationTracked(ort_value_data);
  }
  const bool can_use_imported_memory =
      uses_imported_memory && QnnExternalResourceImporterImpl::FindImportMemory(ort_value_data);
  // App-owned host allocations imported through the external resource importer. Their QNN mem handles are retained
  // across runs until the import handle is released. This does not require the shared-memory allocator option.
  if (uses_shared_memory && !has_matching_shared_allocation && IsNpuBackend(qnn_backend_manager_->GetQnnBackendType())) {
    has_matching_shared_allocation = QnnExternalResourceImporterImpl::FindImportedHostMemory(ort_value_data).has_value();
  }
#else
  const bool can_use_imported_memory = false;
#endif
  const bool can_use_shared_memory = uses_shared_memory && has_matching_shared_allocation;

  if (uses_imported_memory && !can_use_imported_memory) {
    return MAKE_EP_FAIL("GPU DEFAULT memory is not a registered imported memory handle.");
  }

  if (can_use_shared_memory || can_use_imported_memory) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "Setting Qnn_Tensor_t memHandle to ORT tensor shared memory.");
    Qnn_MemHandle_t qnn_mem_handle{};
    RETURN_IF_ERROR(qnn_backend_manager_->GetOrRegisterContextMemHandle(qnn_context, ort_value_data, qnn_tensor,
                                                                        qnn_mem_handle));
    SetQnnTensorMemType(qnn_tensor, QNN_TENSORMEMTYPE_MEMHANDLE);
    SetQnnTensorMemHandle(qnn_tensor, qnn_mem_handle);
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "Setting Qnn_Tensor_t clientBuf to ORT tensor memory.");
    SetQnnTensorMemType(qnn_tensor, QNN_TENSORMEMTYPE_RAW);
    SetQnnTensorClientBuf(qnn_tensor, ort_value_data, ort_value_data_size);
    if (!zero_copy_fallback_warned_ &&
        (uses_shared_memory || uses_imported_memory || qnn_allocator_type != QnnAllocatorType::NONE)) {
      zero_copy_fallback_warned_ = true;
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                  "QNN zero-copy memory binding was not used; falling back to clientBuf.");
    }
  }

  return Ort::Status();
}

Ort::Status QnnModel::RetrieveGraph(GraphInfo& graph_info, Qnn_ContextHandle_t context) {
  // RetrieveGraph leaves the emitter unchanged on failure, so metadata remains
  // attached to the same graph/context pair until a replacement succeeds.
  RETURN_IF_ERROR(QnnGraph().RetrieveGraph(context, graph_info.Name()));
  graph_info.ResetHandles(QnnGraph().Graph(), QnnGraph().Context());
  return Ort::Status();
}

Ort::Status QnnModel::RecoverFromSSR(const Ort::Logger& logger, const qnn::EpContextIoDispatch& io_dispatch) {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    return MAKE_EP_FAIL("QAIRT context recovery is not implemented.");
  }
#endif

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
              ("SSR recovery: reloading QNN context for graph: " + graph_info_->Name()).c_str());

  Qnn_ContextHandle_t old_context = graph_info_->GraphContext();

  // Clear tensor I/O metadata (will be rebuilt after recovery).
  qnn_input_infos_.clear();
  qnn_output_infos_.clear();

  Qnn_ContextHandle_t new_context = nullptr;

  {
    // Serialize the check → release → create → register sequence across all models
    // sharing this QnnBackendManager.  Without this lock, concurrent SSR recovery in
    // weight-sharing scenarios causes double-free or stale-context reads.
    std::lock_guard<std::mutex> recovery_lock(qnn_backend_manager_->GetContextRecoveryMutex());

    if (qnn_backend_manager_->HasContextHandle(old_context)) {
      // We are the first model to recover from this SSR event.
      // Free the old (shared) context and create a new one from the binary.
      qnn_backend_manager_->ReleaseSpecificContextHandle(old_context);
      RETURN_IF_ERROR(qnn_backend_manager_->ReloadContextForSSR(
          context_bin_filepath_, max_spill_fill_size_, new_context, io_dispatch));
    } else {
      // Another model already recovered and recreated the context from this binary.
      // Reuse it — it's the only context remaining in context_map_.
      new_context = qnn_backend_manager_->GetQnnContext(0);
    }
  }  // release recovery_lock

  // Retrieve our graph and replace both handle pairs (tensor metadata is preserved).
  RETURN_IF_ERROR(RetrieveGraph(*graph_info_, new_context));

  // Re-build the tensor I/O metadata against the new graph handles.
  RETURN_IF_ERROR(SetupQnnInputOutput(logger));

  // The freshly retrieved graph handle does not carry runtime graph configs, so re-apply them.
  return ApplyRuntimeGraphConfigs(runtime_graph_configs_, logger);
}

Ort::Status QnnModel::BindGraphInputOutput(OrtKernelContext* context, const Ort::Logger& logger,
                                           std::vector<Qnn_Tensor_t>& qnn_inputs,
                                           std::vector<Qnn_Tensor_t>& qnn_outputs) {
  using namespace qnn::utils;
  auto TensorDataSize = [&ort_api = api_ptrs_.ort_api](auto ort_tensor) -> size_t {
    OrtTensorTypeAndShapeInfo* tensor_type_and_shape = nullptr;
    OrtStatusPtr tensor_status = ort_api.GetTensorTypeAndShape(ort_tensor, &tensor_type_and_shape);
    if (tensor_status != nullptr) {
      ort_api.ReleaseStatus(tensor_status);
      return 0;
    }
    size_t length;
    tensor_status = ort_api.GetTensorShapeElementCount(tensor_type_and_shape, &length);
    if (tensor_status != nullptr) {
      ort_api.ReleaseStatus(tensor_status);
      ort_api.ReleaseTensorTypeAndShapeInfo(tensor_type_and_shape);
      return 0;
    }
    ONNXTensorElementDataType element_type;
    tensor_status = ort_api.GetTensorElementType(tensor_type_and_shape, &element_type);
    if (tensor_status != nullptr) {
      ort_api.ReleaseStatus(tensor_status);
      ort_api.ReleaseTensorTypeAndShapeInfo(tensor_type_and_shape);
      return 0;
    }
    size_t element_size = GetElementSizeByType(element_type);
    ort_api.ReleaseTensorTypeAndShapeInfo(tensor_type_and_shape);
    return element_size * length;
  };

  auto ValidateInput = [&ort_api = api_ptrs_.ort_api](const OrtValue* ort_tensor, const shape::IoContract& input,
                                                      std::vector<int64_t>& actual_shape, size_t& byte_size) -> Ort::Status {
    OrtTensorTypeAndShapeInfo* info = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorTypeAndShape(ort_tensor, &info));
    auto release = gsl::finally([&]() { ort_api.ReleaseTensorTypeAndShapeInfo(info); });
    ONNXTensorElementDataType element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorElementType(info, &element_type));
    size_t rank = 0;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetDimensionsCount(info, &rank));
    actual_shape.resize(rank);
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetDimensions(info, actual_shape.data(), rank));
    RETURN_IF_ERROR(shape::ValidateRunInput(input, static_cast<int32_t>(element_type), actual_shape));
    size_t length = 0;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorShapeElementCount(info, &length));
    byte_size = GetElementSizeByType(element_type) * length;
    return Ort::Status();
  };

  const auto* contract = shape_.GetShapeContract();
  // Indexed by ORT input position, independent of physical ordering and elided inputs.
  std::vector<std::pair<const OrtValue*, size_t>> validated_inputs;
  if (contract != nullptr) {
    size_t input_count = 0;
    ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.KernelContext_GetInputCount(context, &input_count));
    validated_inputs.resize(input_count);
    std::vector<int64_t> input_shape;
    // Validate all partition inputs before any physical binding (binding may register mem handles).
    for (const auto& input : contract->inputs) {
      RETURN_IF(input.ort_index >= input_count,
                ("[shape binding] partition input index is out of range: " + std::to_string(input.ort_index)).c_str());
      auto& validated = validated_inputs[input.ort_index];
      ORT_CXX_RETURN_ON_API_FAIL(
          api_ptrs_.ort_api.KernelContext_GetInput(context, input.ort_index, &validated.first));
      RETURN_IF_ERROR(ValidateInput(validated.first, input, input_shape, validated.second));
    }
    for (const auto& input : qnn_input_infos_) {
      RETURN_IF(input.ort_index >= validated_inputs.size() || validated_inputs[input.ort_index].first == nullptr,
                ("[shape binding] no contract for partition input index " + std::to_string(input.ort_index)).c_str());
    }
  }

  qnn_inputs.reserve(qnn_input_infos_.size());

  for (const auto& qnn_input_info : qnn_input_infos_) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("model_input = " + qnn_input_info.tensor_wrapper->GetName() +
                 " index = " + std::to_string(qnn_input_info.ort_index))
                    .c_str());
    const OrtValue* ort_input_tensor = nullptr;
    size_t ort_tensor_size = 0;
    if (contract != nullptr) {
      const auto& validated = validated_inputs[qnn_input_info.ort_index];
      ort_input_tensor = validated.first;
      ort_tensor_size = validated.second;
    } else {
      ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.KernelContext_GetInput(context, qnn_input_info.ort_index, &ort_input_tensor));
      ort_tensor_size = TensorDataSize(ort_input_tensor);
    }
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Qnn tensor size: " + std::to_string(qnn_input_info.tensor_byte_size) +
                 " Ort tensor size: " + std::to_string(ort_tensor_size))
                    .c_str());
    RETURN_IF_NOT(qnn_input_info.tensor_byte_size == ort_tensor_size,
                  "ORT Tensor data size does not match QNN tensor data size.");

    qnn_inputs.push_back(qnn_input_info.tensor_wrapper->GetQnnTensor());

    const OrtMemoryInfo* input_tensor_mem_info = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.GetTensorMemoryInfo(ort_input_tensor, &input_tensor_mem_info));

    const void* raw_data;
    ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.GetTensorData(ort_input_tensor, &raw_data));

    RETURN_IF_ERROR(BindQnnTensorMemoryToOrtValueMemory(
        logger,
        static_cast<const OrtMemoryInfo*>(input_tensor_mem_info),
        const_cast<void*>(raw_data), qnn_input_info.tensor_byte_size,
        graph_info_->GraphContext(),
        qnn_inputs.back()));
  }

  qnn_outputs.reserve(qnn_output_infos_.size());

  for (auto& qnn_output_info : qnn_output_infos_) {
    const std::string& model_output_name = qnn_output_info.tensor_wrapper->GetName();
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("model_output = " + model_output_name +
                 " index = " + std::to_string(qnn_output_info.ort_index))
                    .c_str());
    const auto* output_shape = contract != nullptr ? shape_.GetOutputShape(qnn_output_info.ort_index)
                                                   : &GetOutputInfo(model_output_name)->shape_;
    RETURN_IF(contract != nullptr && output_shape == nullptr,
              ("Shape contract has no entry for output: " + model_output_name).c_str());
    OrtValue* ort_output_tensor = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.KernelContext_GetOutput(context,
                                                                         qnn_output_info.ort_index,
                                                                         output_shape->data(),
                                                                         output_shape->size(),
                                                                         &ort_output_tensor));

    auto ort_tensor_size = TensorDataSize(ort_output_tensor);
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Qnn tensor size: " + std::to_string(qnn_output_info.tensor_byte_size) +
                 " Ort tensor size: " + std::to_string(ort_tensor_size))
                    .c_str());
    RETURN_IF_NOT(qnn_output_info.tensor_byte_size == ort_tensor_size,
                  "ORT Tensor data size does not match QNN tensor data size");

    qnn_outputs.push_back(qnn_output_info.tensor_wrapper->GetQnnTensor());

    const OrtMemoryInfo* output_tensor_mem_info = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.GetTensorMemoryInfo(ort_output_tensor, &output_tensor_mem_info));

    void* mutable_data;
    ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.GetTensorMutableData(ort_output_tensor, &mutable_data));

    RETURN_IF_ERROR(BindQnnTensorMemoryToOrtValueMemory(
        logger,
        static_cast<const OrtMemoryInfo*>(output_tensor_mem_info),
        mutable_data, qnn_output_info.tensor_byte_size,
        graph_info_->GraphContext(),
        qnn_outputs.back()));
  }

  return Ort::Status();
}

Ort::Status QnnModel::BindAndExecuteGraph(OrtKernelContext* context,
                                          const Ort::Logger& logger,
                                          Qnn_ErrorHandle_t& execute_status,
                                          QnnEpProfiler* ort_profiler) {
  std::vector<Qnn_Tensor_t> qnn_inputs, qnn_outputs;
  RETURN_IF_ERROR(BindGraphInputOutput(context, logger, qnn_inputs, qnn_outputs));

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Start execute QNN graph:" + graph_info_->Name()).c_str());

  qnn::profile::ProfilingInfo profiling_info;
  QnnProfilingScope profiling_scope;
  RETURN_IF_ERROR(qnn_backend_manager_->GetProfilingManager().CreateGraphProfilingScope(
      profiling_info,
      graph_info_->Name(),
      OrtProfilingOperation::EXECUTE,
      ProfilingMethodType::EXECUTE,
      ort_profiler,
      logger,
      profiling_scope));
  auto profile_backend_handle = profiling_scope.Handle();

  auto thread_id = std::this_thread::get_id();

  // SetPerThreadHtpPowerConfigs(true) issues SetState(RUN_START), which increments
  // inflight_run_count_ under state_mutex_ *before* dispatching to the perf setter.
  // If that pre-run call fails after the increment, or an exception unwinds before
  // the paired RUN_DONE runs, the count leaks. A leaked count permanently gates the
  // release timer (its TIMEOUT relax is skipped unless inflight_run_count_ == 0),
  // pinning the HTP boosted for the rest of the session. Establish the RUN_DONE
  // scope guard *before* the RUN_START call so it fires on every exit path,
  // including a failing pre-run call. SetState(RUN_DONE) clamps the counter at 0,
  // so an unpaired relax (e.g. a RUN_START rejected before it incremented) is
  // harmless. The compile path already gets this guarantee via HtpPowerStateGuard;
  // this brings the per-inference hot path to parity.
  bool run_done_handled = false;
  auto power_relax = gsl::finally([&]() {
    if (run_done_handled) {
      return;
    }
    // A scope-exit callback must not throw/return, so log rather than propagate.
    Ort::Status relax_status = qnn_backend_manager_->SetPerThreadHtpPowerConfigs(thread_id, false);
    if (!relax_status.IsOK()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                  ("Post-run HTP power relax failed on scope exit: " + relax_status.GetErrorMessage()).c_str());
    }
  });

  RETURN_IF_ERROR(qnn_backend_manager_->SetPerThreadHtpPowerConfigs(thread_id, true));

  const QnnGraphProfile graph_profile(profile_backend_handle);
  GraphExecutionResult execution_result;
  RETURN_IF_ERROR(graph_emitter_->Execute(qnn_inputs.data(),
                                          static_cast<uint32_t>(qnn_inputs.size()),
                                          qnn_outputs.data(),
                                          static_cast<uint32_t>(qnn_outputs.size()),
                                          &graph_profile,
                                          execution_result));
  execute_status = static_cast<Qnn_ErrorHandle_t>(execution_result.native_error_code);

  profiling_scope.Complete(profiling_info);

  // Relax on the normal path first to preserve the original relax -> extract-profiling
  // order, then mark handled so the scope guard above becomes a no-op. Log instead of
  // early-returning on failure: the RUN_DONE decrement already happened inside SetState
  // (before its dispatch), and returning here would needlessly skip profiling extraction.
  {
    Ort::Status relax_status = qnn_backend_manager_->SetPerThreadHtpPowerConfigs(thread_id, false);
    run_done_handled = true;
    if (!relax_status.IsOK()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                  ("Post-run HTP power relax failed: " + relax_status.GetErrorMessage()).c_str());
    }
  }

  bool queued_for_ort = false;
#if QNN_ORT_EP_PROFILING_API_ENABLED
  if (ort_profiler != nullptr) {
    // HTP detailed events can be published after graphExecute returns. Keep the shared profile
    // handle alive until StopEvent, then extract and attach the complete event tree to this ORT scope.
    ort_profiler->QueueExecuteProfilingExtraction(std::move(profiling_info));
    queued_for_ort = true;
  }
#endif
  if (!queued_for_ort && profiling_scope.Active()) {
    RETURN_IF_ERROR(qnn_backend_manager_->GetProfilingManager().ExtractBackendProfilingInfo(profiling_info, logger));
  }

  return Ort::Status();
}

Ort::Status QnnModel::ExecuteGraph(OrtKernelContext* context,
                                   const Ort::Logger& logger,
                                   const qnn::EpContextIoDispatch& io_dispatch,
                                   QnnEpProfiler* ort_profiler) {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    return ExecuteQairtGraph(context, logger, ort_profiler);
  }
#endif

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "QnnModel::ExecuteGraphs");
  size_t num_inputs;
  ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.KernelContext_GetInputCount(context, &num_inputs));

  size_t num_outputs;
  ORT_CXX_RETURN_ON_API_FAIL(api_ptrs_.ort_api.KernelContext_GetOutputCount(context, &num_outputs));
  RETURN_IF_NOT(qnn_input_infos_.size() <= num_inputs, "Inconsistent input sizes");
  RETURN_IF_NOT(qnn_output_infos_.size() == num_outputs, "Inconsistent output sizes");

  // Hold graph_exec_mutex_ for the entire bind+execute sequence (including any SSR recovery)
  // to prevent data races on qnn_input_infos_/qnn_output_infos_ when multiple threads call
  // session.Run() on the same session.
  std::lock_guard<std::mutex> lock(graph_exec_mutex_);

  // Proactively recover if a sibling model already freed this context during its own SSR
  // recovery (multi-partition / weight-sharing scenarios). Check under context_recovery_mutex_
  // to avoid racing with concurrent modifications to context_map_.
  if (!context_bin_filepath_.empty()) {
    bool context_is_stale = false;
    {
      std::lock_guard<std::mutex> recovery_lock(qnn_backend_manager_->GetContextRecoveryMutex());
      context_is_stale = !qnn_backend_manager_->HasContextHandle(graph_info_->GraphContext());
    }
    if (context_is_stale) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                  "SSR recovery: context was already freed by another QnnModel in the same context, "
                  "recovering proactively.");
      RETURN_IF_ERROR(RecoverFromSSR(logger, io_dispatch));
    }
  }

  // First attempt: bind tensors and execute.
  Qnn_ErrorHandle_t execute_status = QNN_GRAPH_NO_ERROR;
#if QNN_ORT_EP_PROFILING_API_ENABLED
  const size_t pending_extraction_mark =
      ort_profiler ? ort_profiler->MarkPendingExecuteProfilingExtractions() : 0;
#endif
  RETURN_IF_ERROR(BindAndExecuteGraph(context, logger, execute_status, ort_profiler));

  if (IsQnnSsrError(execute_status)) {
#if QNN_ORT_EP_PROFILING_API_ENABLED
    if (ort_profiler) {
      ort_profiler->DiscardPendingExecuteProfilingExtractionsSince(pending_extraction_mark);
    }
#endif
    if (QNN_GET_ERROR_CODE(execute_status) == QNN_COMMON_ERROR_SYSTEM_COMMUNICATION_FATAL) {
      return LogUnrecoverableSsrError(
          logger, "NPU crashed. Fatal SSR communication failure. " +
                      utils::FormatQnnError(qnn_backend_manager_->GetQnnInterface(), execute_status));
    }

    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR,
                "NPU crashed. SSR detected during QNN graph execute.");
    if (!context_bin_filepath_.empty()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "Attempting SSR recovery.");
      RETURN_IF_ERROR(RecoverFromSSR(logger, io_dispatch));

      // Retry once with fresh context and re-bound tensors.
      RETURN_IF_ERROR(BindAndExecuteGraph(context, logger, execute_status, ort_profiler));
      if (IsQnnSsrError(execute_status)) {
#if QNN_ORT_EP_PROFILING_API_ENABLED
        if (ort_profiler) {
          ort_profiler->DiscardPendingExecuteProfilingExtractionsSince(pending_extraction_mark);
        }
#endif
        const std::string message = "NPU crashed again after SSR recovery. " +
                                    utils::FormatQnnError(qnn_backend_manager_->GetQnnInterface(), execute_status);
        return Ort::Status(message.c_str(), QNN_SSR_UNRECOVERABLE_ERROR_CODE);
      }
      if (QNN_GRAPH_NO_ERROR == QNN_GET_ERROR_CODE(execute_status)) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "SSR recovery succeeded.");
      }
    } else {
      // No context binary filepath — either JIT mode or embed_mode=1.
      // SSR recovery requires a context binary on disk to reload from, so skip recovery.
      return LogUnrecoverableSsrError(
          logger,
          "NPU crashed. SSR detected. Recovery not supported"
          " (no context binary on disk — JIT or embed_mode=1). " +
              utils::FormatQnnError(qnn_backend_manager_->GetQnnInterface(), execute_status));
    }
  }

  if (QNN_GRAPH_NO_ERROR != QNN_GET_ERROR_CODE(execute_status)) {
    return MAKE_EP_FAIL(("QNN graph execute error. " +
                         utils::FormatQnnError(qnn_backend_manager_->GetQnnInterface(), execute_status))
                            .c_str());
  }

  return Ort::Status();
}

// Setup information for Qnn inputs/outputs used during execution.
Ort::Status QnnModel::SetupTensors(std::vector<QnnTensorInfo>& qnn_tensor_infos,
                                   const std::vector<QnnTensorWrapper>& tensor_wrappers,
                                   bool is_input) {
  size_t tensor_count = tensor_wrappers.size();
  if (tensor_count == 0) {
    RETURN_IF_NOT(is_input, "The count of graph outputs should be nonzero!");
    RETURN_IF_NOT(IsGpuBackend(qnn_backend_type_),
                  "Having zero graph inputs is not supported on this backend.");
    qnn_tensor_infos.clear();
    return Ort::Status();
  }

  if (is_input) {
    auto input_count = graph_inputs_.indices.size();
    RETURN_IF(input_count < tensor_count, "The count of graph inputs should be at least the count of tensor_wrapper!");
    qnn_tensor_infos.resize(input_count);
  } else {
    auto output_count = graph_outputs_.indices.size();
    RETURN_IF(output_count < tensor_count, "The count of graph outputs should be at least the count of tensor_wrapper!");
    qnn_tensor_infos.resize(output_count);
  }

  for (auto& tensor_wrapper : tensor_wrappers) {
    if (is_input && std::any_of(unbound_graph_inputs_.begin(), unbound_graph_inputs_.end(),
                                [&](const UnconsumedGraphInput& u) { return u.name == tensor_wrapper.GetName(); })) {
      continue;  // No ORT input to bind.
    }
    RETURN_IF(utils::QnnTensorHasDynamicShape(tensor_wrapper.GetQnnTensor()),
              ("QNN tensor (" + tensor_wrapper.GetName() + ") has dynamic shape. This is not supported yet.").c_str());

    const size_t length = utils::GetQnnTensorDataSizeInBytes(tensor_wrapper.GetTensorDims(),
                                                             tensor_wrapper.GetTensorDataType());
    const auto& tensor_name = tensor_wrapper.GetName();
    auto qnn_index = is_input ? GetGraphInputIndex(tensor_name) : GetOutputIndex(tensor_name);
    auto ort_index = is_input ? GetOrtInputIndex(tensor_name) : qnn_index;
    RETURN_IF(qnn_index >= qnn_tensor_infos.size(),
              ("QNN tensor index is out of range for tensor: " + tensor_name).c_str());

    QnnTensorInfo& qnn_tensor_info = qnn_tensor_infos[qnn_index];
    qnn_tensor_info.tensor_wrapper = &tensor_wrapper;
    qnn_tensor_info.tensor_byte_size = static_cast<uint32_t>(length);
    qnn_tensor_info.ort_index = ort_index;
  }
  // The number of graph inputs/outputs and the number of tensor wrappers may not match.
  // - For example, for ResizeNearestNeighbor op, Qnn only cares about the 1st input,
  //   so the rest of the inputs are not converted to tensor wrappers.
  // - However, these remaining inputs still appear in the graph inputs, resulting in
  //   a discrepancy in the input quantities.
  // If not all inputs/outputs are used, erase the empty allocations in qnn_tensor_infos.
  qnn_tensor_infos.erase(std::remove_if(qnn_tensor_infos.begin(),
                                        qnn_tensor_infos.end(),
                                        [](QnnTensorInfo qnn_tensor_info) { return qnn_tensor_info.tensor_wrapper == nullptr; }),
                         qnn_tensor_infos.end());
  return Ort::Status();
}

void QnnModel::LogTensorDetails(QnnModelWrapper& qnn_model_wrapper,
                                const std::string& graph_name,
                                const std::string& json_qnn_graph_path,
                                const Ort::Logger& logger) const {
  // Only generate tensor details if we have a path to write to
  if (json_qnn_graph_path.empty()) {
    return;
  }

  // Helper lambda to convert Qnn_DataType_t to string
#define QNN_DATATYPE_CASE(type) \
  case type:                    \
    return #type

  auto QnnDataTypeToString = [](Qnn_DataType_t data_type) -> std::string_view {
    switch (data_type) {
      QNN_DATATYPE_CASE(QNN_DATATYPE_INT_8);
      QNN_DATATYPE_CASE(QNN_DATATYPE_INT_16);
      QNN_DATATYPE_CASE(QNN_DATATYPE_INT_32);
      QNN_DATATYPE_CASE(QNN_DATATYPE_INT_64);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UINT_8);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UINT_16);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UINT_32);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UINT_64);
      QNN_DATATYPE_CASE(QNN_DATATYPE_FLOAT_16);
      QNN_DATATYPE_CASE(QNN_DATATYPE_FLOAT_32);
      QNN_DATATYPE_CASE(QNN_DATATYPE_SFIXED_POINT_8);
      QNN_DATATYPE_CASE(QNN_DATATYPE_SFIXED_POINT_16);
      QNN_DATATYPE_CASE(QNN_DATATYPE_SFIXED_POINT_32);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UFIXED_POINT_8);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UFIXED_POINT_16);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UFIXED_POINT_32);
      QNN_DATATYPE_CASE(QNN_DATATYPE_BOOL_8);
      QNN_DATATYPE_CASE(QNN_DATATYPE_SFIXED_POINT_4);
      QNN_DATATYPE_CASE(QNN_DATATYPE_UFIXED_POINT_4);
      default:
        return "QNN_DATATYPE_UNDEFINED";
    }
  };

#undef QNN_DATATYPE_CASE

  // Build JSON log structure
  nlohmann::json tensor_log;
  tensor_log["graph_name"] = graph_name;
  tensor_log["inputs"] = nlohmann::json::array();
  tensor_log["initializers"] = nlohmann::json::array();

  size_t total_input_size = 0;
  size_t num_inputs = 0;
  size_t total_initializer_size = 0;
  size_t num_initializers = 0;

  // Collect input tensor information
  const Ort::ConstGraph graph(&qnn_model_wrapper.GetOrtGraph());
  for (const Ort::ConstValueInfo& input : graph.GetInputs()) {
    const std::string input_name = input.GetName();

    // Skip if it's an initializer
    if (qnn_model_wrapper.IsConstantInput(input_name)) {
      continue;
    }

    // Check if this tensor exists in the QNN model
    if (qnn_model_wrapper.IsQnnTensorWrapperExist(input_name)) {
      const auto& tensor_wrapper = qnn_model_wrapper.GetQnnTensorWrapper(input_name);
      const auto& qnn_tensor = tensor_wrapper.GetQnnTensor();

      Qnn_DataType_t data_type = tensor_wrapper.GetTensorDataType();
      const auto& dims = tensor_wrapper.GetTensorDims();
      size_t size_bytes = utils::GetQnnTensorDataSizeInBytes(dims, data_type);
      uint32_t num_elements = CalcQnnTensorNumElems(qnn_tensor);

      nlohmann::json input_info;
      input_info["name"] = input_name;
      input_info["datatype"] = QnnDataTypeToString(data_type);
      input_info["num_elements"] = num_elements;
      input_info["size_bytes"] = size_bytes;

      tensor_log["inputs"].push_back(input_info);
      total_input_size += size_bytes;
      num_inputs++;
    }
  }

  // Build a map of initializer names to the operators that use them
  std::unordered_map<std::string, std::vector<std::string>> initializer_to_ops;

  for (const Ort::ConstNode& node : graph.GetNodes()) {
    if (static_cast<const OrtNode*>(node) == nullptr) {
      continue;
    }

    const std::string op_type = node.GetOperatorType();
    const std::string node_name = node.GetName();

    // Check each input of the node
    for (const Ort::ConstValueInfo& input : node.GetInputs()) {
      if (static_cast<const OrtValueInfo*>(input) == nullptr) {
        continue;
      }

      const std::string input_name = input.GetName();

      // Check if this input is an initializer
      if (qnn_model_wrapper.IsConstantInput(input_name)) {
        // Add this operator to the list of operators using this initializer
        std::string op_info = op_type + " (" + node_name + ")";
        initializer_to_ops[input_name].push_back(op_info);
      }
    }
  }

  // Collect initializer tensor information with operator usage
  for (const Ort::ConstValueInfo& initializer : graph.GetInitializers()) {
    const std::string initializer_name = initializer.GetName();

    // Check if this tensor exists in the QNN model
    if (qnn_model_wrapper.IsQnnTensorWrapperExist(initializer_name)) {
      const auto& tensor_wrapper = qnn_model_wrapper.GetQnnTensorWrapper(initializer_name);
      const auto& qnn_tensor = tensor_wrapper.GetQnnTensor();

      Qnn_DataType_t data_type = tensor_wrapper.GetTensorDataType();
      const auto& dims = tensor_wrapper.GetTensorDims();
      size_t size_bytes = utils::GetQnnTensorDataSizeInBytes(dims, data_type);
      uint32_t num_elements = CalcQnnTensorNumElems(qnn_tensor);

      nlohmann::json init_info;
      init_info["name"] = initializer_name;
      init_info["datatype"] = QnnDataTypeToString(data_type);
      init_info["num_elements"] = num_elements;
      init_info["size_bytes"] = size_bytes;

      // Add operator information if available
      auto it = initializer_to_ops.find(initializer_name);
      if (it != initializer_to_ops.end() && !it->second.empty()) {
        init_info["used_by_operators"] = it->second;
      } else {
        init_info["used_by_operators"] = nlohmann::json::array();
      }

      tensor_log["initializers"].push_back(init_info);
      total_initializer_size += size_bytes;
      num_initializers++;
    }
  }

  // Add summary statistics
  tensor_log["summary"]["num_inputs"] = num_inputs;
  tensor_log["summary"]["total_input_size_bytes"] = total_input_size;
  tensor_log["summary"]["num_initializers"] = num_initializers;
  tensor_log["summary"]["total_initializer_size_bytes"] = total_initializer_size;
  tensor_log["summary"]["total_graph_size_bytes"] = total_input_size + total_initializer_size;
  tensor_log["summary"]["total_graph_size_mb"] = (total_input_size + total_initializer_size) / 1024.0 / 1024.0;

  // Write JSON log to file
  std::string tensor_log_path = json_qnn_graph_path;
  size_t ext_pos = tensor_log_path.find_last_of('.');
  if (ext_pos != std::string::npos) {
    tensor_log_path = tensor_log_path.substr(0, ext_pos) + "_tensor_log.json";
  } else {
    tensor_log_path += "_tensor_log.json";
  }

  std::ofstream tensor_log_file(tensor_log_path);
  if (tensor_log_file.is_open()) {
    tensor_log_file << tensor_log.dump(2);  // Pretty print with 2-space indentation
    tensor_log_file.close();
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_INFO, ("Tensor log saved to: " + tensor_log_path).c_str());
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, ("Could not open tensor log file: " + tensor_log_path).c_str());
  }
}

Ort::Status QnnModel::DeserializeGraphInfoFromBinaryInfo(const QnnSystemContext_GraphInfo_t& qnn_sys_ctx_graph_info,
                                                         const Qnn_ContextHandle_t& context) {
  std::vector<QnnTensorWrapper> input_tensor_wrappers;
  std::vector<QnnTensorWrapper> output_tensor_wrappers;

  std::string graph_name;
  Qnn_Tensor_t* input_tensors = nullptr;
  Qnn_Tensor_t* output_tensors = nullptr;
  uint32_t graph_input_num = 0;
  uint32_t graph_output_num = 0;
  if (qnn_sys_ctx_graph_info.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
    RETURN_IF(qnn_sys_ctx_graph_info.graphInfoV1.graphName == nullptr,
              "Context graph name is null.");
    graph_name.assign(qnn_sys_ctx_graph_info.graphInfoV1.graphName);
    graph_input_num = qnn_sys_ctx_graph_info.graphInfoV1.numGraphInputs;
    graph_output_num = qnn_sys_ctx_graph_info.graphInfoV1.numGraphOutputs;

    input_tensors = qnn_sys_ctx_graph_info.graphInfoV1.graphInputs;
    output_tensors = qnn_sys_ctx_graph_info.graphInfoV1.graphOutputs;
  }
#if QNN_API_VERSION_MAJOR == 2 && (QNN_API_VERSION_MINOR >= 18)  // start from 2.25
  else if (qnn_sys_ctx_graph_info.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
    RETURN_IF(qnn_sys_ctx_graph_info.graphInfoV2.graphName == nullptr,
              "Context graph name is null.");
    graph_name.assign(qnn_sys_ctx_graph_info.graphInfoV2.graphName);
    graph_input_num = qnn_sys_ctx_graph_info.graphInfoV2.numGraphInputs;
    graph_output_num = qnn_sys_ctx_graph_info.graphInfoV2.numGraphOutputs;

    input_tensors = qnn_sys_ctx_graph_info.graphInfoV2.graphInputs;
    output_tensors = qnn_sys_ctx_graph_info.graphInfoV2.graphOutputs;
  }
#endif
#if QNN_API_VERSION_MAJOR == 2 && (QNN_API_VERSION_MINOR >= 21)  // start from 2.28
  else if (qnn_sys_ctx_graph_info.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
    RETURN_IF(qnn_sys_ctx_graph_info.graphInfoV3.graphName == nullptr,
              "Context graph name is null.");
    graph_name.assign(qnn_sys_ctx_graph_info.graphInfoV3.graphName);
    graph_input_num = qnn_sys_ctx_graph_info.graphInfoV3.numGraphInputs;
    graph_output_num = qnn_sys_ctx_graph_info.graphInfoV3.numGraphOutputs;

    input_tensors = qnn_sys_ctx_graph_info.graphInfoV3.graphInputs;
    output_tensors = qnn_sys_ctx_graph_info.graphInfoV3.graphOutputs;
  }
#endif
  else {
    return MAKE_EP_FAIL("Unsupported context graph info version.");
  }
  RETURN_IF(nullptr == input_tensors, "Graph from cached context doesn't have any inputs.");
  RETURN_IF(nullptr == output_tensors, "Graph from cached context doesn't have any outputs.");

  // Copy graph input
  for (size_t i = 0; i < graph_input_num; ++i) {
    QnnTensorWrapper tensorwrapper;
    RETURN_IF_ERROR(tensorwrapper.Init(input_tensors[i]));
    input_tensor_wrappers.push_back(std::move(tensorwrapper));
  }
  // Copy graph output
  for (size_t i = 0; i < graph_output_num; ++i) {
    QnnTensorWrapper tensorwrapper;
    RETURN_IF_ERROR(tensorwrapper.Init(output_tensors[i]));
    output_tensor_wrappers.push_back(std::move(tensorwrapper));
  }

  auto graph_info = std::make_unique<GraphInfo>(nullptr,
                                                graph_name,
                                                nullptr,
                                                std::move(input_tensor_wrappers),
                                                std::move(output_tensor_wrappers));
  RETURN_IF_ERROR(RetrieveGraph(*graph_info, context));
  graph_info_ = std::move(graph_info);

  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
