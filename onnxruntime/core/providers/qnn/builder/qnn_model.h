// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/ep_context_io_dispatch.h"
#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape.h"
#include "core/providers/qnn/runtime/qnn/qnn_backend_manager.h"
#include "core/providers/qnn/runtime/qnn/qnn_graph_emitter.h"
#ifdef USE_QAIRT_API
#include "core/providers/qnn/runtime/qairt/qairt_backend_manager.h"
#include "core/providers/qnn/runtime/qairt/qairt_graph_emitter.h"
#include "core/providers/qnn/runtime/qairt/qairt_profiling_manager.h"
#endif
#include "core/providers/qnn/builder/op_tracing/qnn_op_tracing_types.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/rpcmem_library.h"

namespace onnxruntime {
namespace qnn {

class QnnEpProfiler;

struct QnnTensorInfo {
  const QnnTensorWrapper* tensor_wrapper = nullptr;
  uint32_t tensor_byte_size = 0;
  size_t ort_index = 0;
};

// Configuration for QnnModel::ComposeGraph and QnnModel::SetGraphInputOutputInfo.
struct QnnModelContext {
  const OrtGraph& ort_graph;
  const OrtNode& fused_node;
  const Ort::Logger& logger;

  // Names in ONNX declaration order, absent when loading from cached context.
  const std::vector<std::string>* onnx_input_names = nullptr;
  const std::vector<std::string>* onnx_output_names = nullptr;

  const ModelSettings* model_settings = nullptr;
  const QnnGraph_Config_t** graph_configs = nullptr;

  // Used by offload_graph_io_quantization to map internal QNN names to ONNX names.
  std::unordered_map<std::string, std::string>* tensor_name_overrides = nullptr;
  std::string json_qnn_graph_path;

  // Non-null when tracing is enabled; ComposeGraph writes one OpTraceInfo here.
  OpTraceInfo* op_trace_output = nullptr;

  const std::vector<UnconsumedGraphInput>* unconsumed_inputs = nullptr;

  // Partition-level inference facts shared with builders/fusions during ComposeGraph.
  const shape::InferenceContext* shape_context = nullptr;
  // Frozen partition contract; supplies the fixed (exact or capacity) shape of outputs whose
  // declaration is not static. When null, the contract already attached to the model is used.
  const shape::ShapeContract* shape_contract = nullptr;
};

class QnnModel {
 public:
  QnnModel(QnnBackendManager* qnn_backend_manager,
           const ApiPtrs& api_ptrs)
      : qnn_backend_manager_(qnn_backend_manager),
        backend_manager_(qnn_backend_manager),
        graph_emitter_(qnn_backend_manager->CreateGraphEmitter()),
        api_ptrs_(api_ptrs) {
    qnn_backend_type_ = backend_manager_->GetBackendType();
  }

#ifdef USE_QAIRT_API
  Ort::Status LoadQairtGraph(QairtBackendManager::CachedGraph&& graph);
  QnnModel(std::shared_ptr<QairtBackendManager> backend, std::shared_ptr<QairtProfilingManager> profiler,
           const ApiPtrs& api_ptrs)
      : qnn_backend_type_(backend->GetBackendType()),
        qairt_backend_manager_(std::move(backend)),
        qairt_profiler_(std::move(profiler)),
        backend_manager_(qairt_backend_manager_.get()),
        graph_emitter_(qairt_backend_manager_->CreateGraphEmitter()),
        api_ptrs_(api_ptrs) {}
#endif

  ~QnnModel() = default;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QnnModel);

  Ort::Status ComposeGraph(const QnnModelContext& context);

  Ort::Status FinalizeGraphs(const Ort::Logger& logger);

  Ort::Status SetupQnnInputOutput(const Ort::Logger& logger);

  // Apply runtime-settable HTP graph configs (currently fp16 clamp overflow) on an already
  // finalized graph loaded from a context binary, via QnnGraph_setConfig. Only options confirmed
  // settable on a finalized graph belong here; compile-time-only options must stay in
  // QnnEp::InitQnnHtpGraphConfigs. No-op when the backend is not HTP or nothing applies.
  Ort::Status ApplyRuntimeGraphConfigs(const HtpGraphConfigs_t& configs, const Ort::Logger& logger);

  Ort::Status ExecuteGraph(OrtKernelContext* context,
                           const Ort::Logger& logger,
                           const qnn::EpContextIoDispatch& io_dispatch,
                           QnnEpProfiler* ort_profiler = nullptr);

  const OnnxTensorInfo* GetOutputInfo(const std::string& name) const {
    auto it = graph_outputs_.tensors.find(name);
    if (it == graph_outputs_.tensors.end()) {
      return nullptr;
    }
    return &(it->second);
  }

  Ort::Status SetGraphInputOutputInfo(const QnnModelContext& context);

  // Input index within ORT graph (includes initializers in count)
  size_t GetOrtInputIndex(const std::string& name) const {
    return GetInputOutputIndex(name, graph_inputs_.tensors);
  }

  // Input index excluding initializers
  size_t GetGraphInputIndex(const std::string& name) const {
    auto it = graph_inputs_.indices.find(name);
    if (it == graph_inputs_.indices.end()) {
      ORT_CXX_API_THROW("Input name not found.", ORT_EP_FAIL);
    }
    return it->second;
  }

  size_t GetOutputIndex(const std::string& name) const {
    return GetInputOutputIndex(name, graph_outputs_.tensors);
  }

  Ort::Status DeserializeGraphInfoFromBinaryInfo(const QnnSystemContext_GraphInfo_t& qnn_sys_ctx_graph_info,
                                                 const Qnn_ContextHandle_t& context);

  bool IsConstantInitializer(const OrtGraph& ort_graph,
                             const std::string& tensor_name) const {
    size_t num_initializers = 0;
    OrtStatus* status = api_ptrs_.ort_api.Graph_GetNumInitializers(&ort_graph, &num_initializers);
    if (status != nullptr) {
      return false;  // Return false on error
    }
    std::vector<const OrtValueInfo*> initializers(num_initializers);
    status = api_ptrs_.ort_api.Graph_GetInitializers(&ort_graph, initializers.data(), initializers.size());
    if (status != nullptr) {
      api_ptrs_.ort_api.ReleaseStatus(status);
      return false;
    }

    for (const OrtValueInfo* value_info : initializers) {
      const char* value_info_name = nullptr;
      status = api_ptrs_.ort_api.GetValueInfoName(value_info, &value_info_name);
      if (status != nullptr) {
        continue;  // Skip this initializer on error
      }

      if (std::string(value_info_name) == tensor_name) {
        bool is_constant_initializer = false;
        status = api_ptrs_.ort_api.ValueInfo_IsConstantInitializer(value_info, &is_constant_initializer);
        if (status != nullptr) {
          return false;  // Return false on error
        }
        return is_constant_initializer;
      }
    }
    return false;
  }

  const std::vector<std::string>& GetInputNames() const {
    return graph_inputs_.names;
  }

  const std::vector<std::string>& GetOutputNames() const {
    return graph_outputs_.names;
  }

  const std::unordered_map<std::string, OnnxTensorInfo>& GetInputsInfo() const {
    return graph_inputs_.tensors;
  }

  const std::unordered_map<std::string, OnnxTensorInfo>& GetOutputsInfo() const {
    return graph_outputs_.tensors;
  }

  const std::string& Name() const { return graph_info_->Name(); }

  // Physical QNN I/O descriptors. `name_overrides` (offload_graph_io_quantization) maps compile-time
  // names to the external names stored in the context binary.
  std::vector<shape::PhysicalBinding> GetPhysicalBindings(
      const std::unordered_map<std::string, std::string>* name_overrides = nullptr) const;

  // kCapture records a newly compiled graph's bindings;
  // kVerify requires the contract's recorded bindings to match this graph exactly.
  using PhysicalBindingMode = QnnModelShape::PhysicalBindingMode;

  // Freezes the owned shape contract, independently of SetupQnnInputOutput.
  Ort::Status AttachShapeContract(shape::ShapeContract contract, PhysicalBindingMode mode,
                                  const std::unordered_map<std::string, std::string>* name_overrides = nullptr);

  const shape::ShapeContract* GetShapeContract() const {
    return shape_.GetShapeContract();
  }

  void ClearShapeContract() {
    shape_.contract.reset();
    shape_.output_shapes.clear();
  }

  // Store info needed to reload the QNN context from disk after an SSR.
  // Only applicable to embed_mode=0 (external context binary file); the filepath is empty
  // for embed_mode=1, which disables SSR recovery for that model.
  void SetContextRecoveryInfo(std::string filepath, int64_t max_spill_fill_size,
                              ContextPriority context_priority) {
    context_bin_filepath_ = std::move(filepath);
    max_spill_fill_size_ = max_spill_fill_size;
    context_priority_ = context_priority;
  }

  // Attempt to recover from an SSR (NPU Subsystem Restart) by reloading the QNN context
  // from disk and re-initializing the graph. Only supported for embed_mode=0 models.
  Ort::Status RecoverFromSSR(const Ort::Logger& logger, const qnn::EpContextIoDispatch& io_dispatch);

 private:
  const OrtNodeUnit& GetNodeUnit(const OrtNode* node,
                                 const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_unit_map) const;
  bool GetGraphInfoFromModel(QnnModelWrapper& model_wrapper, const Ort::Logger& logger);

  // Replace the emitter and metadata handle pairs together after successful retrieval.
  // Used by both cached-context loading and SSR recovery.
  Ort::Status RetrieveGraph(GraphInfo& graph_info, Qnn_ContextHandle_t context);

  // Bind ORT tensors to QNN tensors and execute the graph once.
  // Returns QNN_COMMON_ERROR_SYSTEM_COMMUNICATION if an NPU crash is detected,
  // QNN_GRAPH_NO_ERROR on success, or another error code on other failures.
  Ort::Status BindGraphInputOutput(OrtKernelContext* context, const Ort::Logger& logger,
                                   std::vector<Qnn_Tensor_t>& inputs, std::vector<Qnn_Tensor_t>& outputs);
  Ort::Status BindAndExecuteGraph(OrtKernelContext* context,
                                  const Ort::Logger& logger,
                                  Qnn_ErrorHandle_t& execute_status,
                                  QnnEpProfiler* ort_profiler);

  Ort::Status BindQnnTensorMemoryToOrtValueMemory(const Ort::Logger& logger,
                                                  const OrtMemoryInfo* ort_value_memory_info,
                                                  void* ort_value_data,
                                                  uint32_t ort_value_data_size,
                                                  Qnn_ContextHandle_t qnn_context,
                                                  Qnn_Tensor_t& qnn_tensor);

  Ort::Status SetupTensors(std::vector<QnnTensorInfo>& tensors, const std::vector<QnnTensorWrapper>& tensor_wrappers,
                           bool is_input = true);

  void LogTensorDetails(QnnModelWrapper& qnn_model_wrapper,
                        const std::string& graph_name,
                        const std::string& json_qnn_graph_path,
                        const Ort::Logger& logger) const;

  QnnBackendType GetQnnBackendType() { return qnn_backend_type_; }

  size_t GetInputOutputIndex(const std::string& name, const std::unordered_map<std::string, OnnxTensorInfo>& io_info) const {
    auto it = io_info.find(name);
    if (it == io_info.end()) {
      ORT_CXX_API_THROW("Tensor name not found.", ORT_EP_FAIL);
    }
    return it->second.index_;
  }

 private:
  QnnGraphEmitter& QnnGraph() { return static_cast<QnnGraphEmitter&>(*graph_emitter_); }
#ifdef USE_QAIRT_API
  QairtGraphEmitter& QairtGraph() { return static_cast<QairtGraphEmitter&>(*graph_emitter_); }
#endif

  std::unique_ptr<GraphInfo> graph_info_;
  QnnBackendManager* qnn_backend_manager_ = nullptr;
  GraphInputOutputInfo graph_inputs_;
  std::vector<UnconsumedGraphInput> unbound_graph_inputs_;
  GraphInputOutputInfo graph_outputs_;
  std::vector<QnnTensorInfo> qnn_input_infos_;
  std::vector<QnnTensorInfo> qnn_output_infos_;
  QnnBackendType qnn_backend_type_ = QnnBackendType::CPU;

#ifdef USE_QAIRT_API
  Ort::Status FinalizeQairtGraph(const Ort::Logger& logger);
  Ort::Status ExecuteQairtGraph(OrtKernelContext* context, const Ort::Logger& logger, QnnEpProfiler* profiler);
  std::shared_ptr<QairtBackendManager> qairt_backend_manager_;
  std::shared_ptr<QairtProfilingManager> qairt_profiler_;

#endif
  IBackendManager* backend_manager_ = nullptr;
  std::unique_ptr<IGraphEmitter> graph_emitter_;
  // Mutex acquired during graph execution to support multi-threaded inference of a single session.
  std::mutex graph_exec_mutex_;
  const ApiPtrs api_ptrs_;

  // SSR recovery state (embed_mode=0 only). An empty filepath disables recovery.
  std::string context_bin_filepath_;
  int64_t max_spill_fill_size_ = 0;
  ContextPriority context_priority_ = ContextPriority::NORMAL;

  // Runtime graph configs recorded by ApplyRuntimeGraphConfigs for re-application after an SSR
  // re-retrieves the graph handle. See the single-call contract in the .cc.
  HtpGraphConfigs_t runtime_graph_configs_;

  // BindAndExecuteGraph is serialized by graph_exec_mutex_, so one boolean is
  // sufficient to emit a single fallback warning for this model/session.
  bool zero_copy_fallback_warned_ = false;

  QnnModelShape shape_;
};

}  // namespace qnn
}  // namespace onnxruntime
