// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "QnnGraph.h"
#include "QnnInterface.h"
#include "core/providers/qnn/runtime/interfaces/graph_emitter_interface.h"

namespace onnxruntime::qnn {

// Borrows the native configuration array for synchronous graph creation.
class QnnGraphContext final : public IGraphContext {
 public:
  explicit QnnGraphContext(Qnn_ContextHandle_t context, const QnnGraph_Config_t** configs = nullptr)
      : context_(context), configs_(configs) {}
  GraphRuntimeKind RuntimeKind() const override { return GraphRuntimeKind::Qnn; }
  Qnn_ContextHandle_t Context() const { return context_; }
  const QnnGraph_Config_t** Configs() const { return configs_; }

 private:
  Qnn_ContextHandle_t context_;
  const QnnGraph_Config_t** configs_;
};

class QnnGraphProfile final : public IGraphProfile {
 public:
  explicit QnnGraphProfile(Qnn_ProfileHandle_t handle) : handle_(handle) {}
  GraphRuntimeKind RuntimeKind() const override { return GraphRuntimeKind::Qnn; }
  Qnn_ProfileHandle_t Handle() const { return handle_; }

 private:
  Qnn_ProfileHandle_t handle_ = nullptr;
};

// Owns the QNN graph handle and confines QNN graph API dispatch to one class.
// Backend, context, profiling, and memory lifecycles remain owned by
// QnnBackendManager and QnnModel.
class QnnGraphEmitter final : public IGraphEmitter {
 public:
  explicit QnnGraphEmitter(const QNN_INTERFACE_VER_TYPE& qnn_interface);
  ~QnnGraphEmitter() override = default;

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QnnGraphEmitter);

  Ort::Status CreateGraph(const IGraphContext& context, const char* name) override;
  Ort::Status CreateTensor(Qnn_Tensor_t& tensor) override;
  Ort::Status AddNode(const Qnn_OpConfig_t& op) override;

  // Runtime graph settings are applied separately through SetConfig.
  Ort::Status RetrieveGraph(Qnn_ContextHandle_t context, const std::string& name);
  Ort::Status Finalize(const IGraphProfile* profile) override;
  Ort::Status Execute(Qnn_Tensor_t* inputs, uint32_t num_inputs,
                      Qnn_Tensor_t* outputs, uint32_t num_outputs,
                      const IGraphProfile* profile,
                      GraphExecutionResult& result) override;
  Ort::Status SetConfig(const QnnGraph_Config_t** graph_configs);

  // Preserve the QNN-only entry points used by graph-emitter component tests.
  // The common interface adapts profiling objects to these native handles.
  Ort::Status Finalize(Qnn_ProfileHandle_t profile);
  Qnn_ErrorHandle_t Execute(Qnn_Tensor_t* inputs, uint32_t num_inputs,
                            Qnn_Tensor_t* outputs, uint32_t num_outputs,
                            Qnn_ProfileHandle_t profile, Qnn_SignalHandle_t signal) const;

  // Compatibility adapters for existing qnn_def unit-test entry points.
  // Keeping the SDK calls here preserves a single graph API boundary.
  static Qnn_ErrorHandle_t CreateTensor(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                        Qnn_GraphHandle_t graph, Qnn_Tensor_t& tensor);
  static Qnn_ErrorHandle_t AddNode(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                   Qnn_GraphHandle_t graph, const Qnn_OpConfig_t& op);
  static Qnn_ErrorHandle_t RetrieveGraphHandle(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                               Qnn_ContextHandle_t context,
                                               const char* name,
                                               Qnn_GraphHandle_t* graph);

  Qnn_GraphHandle_t Graph() const { return graph_; }
  Qnn_ContextHandle_t Context() const { return context_; }
  const std::string& Name() const { return name_; }

 private:
  const QNN_INTERFACE_VER_TYPE& qnn_interface_;
  Qnn_ContextHandle_t context_ = nullptr;
  Qnn_GraphHandle_t graph_ = nullptr;
  std::string name_;
};

}  // namespace onnxruntime::qnn
