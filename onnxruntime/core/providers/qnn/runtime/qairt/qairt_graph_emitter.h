// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef USE_QAIRT_API

#include <memory>
#include <unordered_map>
#include "QairtCpp/QairtGraph.hpp"
#include "QairtCpp/QairtContext.hpp"
#include "core/providers/qnn/runtime/interfaces/graph_emitter_interface.h"

namespace qairt {
class Api;
}

namespace onnxruntime::qnn {
class QairtProfileAdapter;

class QairtGraphContext final : public IGraphContext {
 public:
  explicit QairtGraphContext(std::shared_ptr<qairt::Context> context,
                             std::shared_ptr<const qairt::GraphConfiguration> configuration = nullptr)
      : context_(std::move(context)), configuration_(std::move(configuration)) {}
  GraphRuntimeKind RuntimeKind() const override { return GraphRuntimeKind::Qairt; }
  const std::shared_ptr<qairt::Context>& Context() const { return context_; }
  const qairt::GraphConfiguration* Configs() const { return configuration_.get(); }

 private:
  std::shared_ptr<qairt::Context> context_;
  std::shared_ptr<const qairt::GraphConfiguration> configuration_;
};

class QairtGraphProfile final : public IGraphProfile {
 public:
  explicit QairtGraphProfile(std::shared_ptr<qairt::Profile> profile) : profile_(std::move(profile)) {}
  GraphRuntimeKind RuntimeKind() const override { return GraphRuntimeKind::Qairt; }
  const std::shared_ptr<qairt::Profile>& Profile() const { return profile_; }

 private:
  std::shared_ptr<qairt::Profile> profile_;
};

class QairtGraphEmitter final : public IGraphEmitter {
 public:
  explicit QairtGraphEmitter(std::shared_ptr<const qairt::Api> api);
  ~QairtGraphEmitter() override = default;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QairtGraphEmitter);
  Ort::Status RetrieveGraph(std::shared_ptr<qairt::Context> context, const std::string& name);
  Ort::Status CreateGraph(const IGraphContext& context, const char* name) override;
  Ort::Status CreateTensor(Qnn_Tensor_t& tensor) override;
  Ort::Status AddNode(const Qnn_OpConfig_t& op) override;
  Ort::Status Finalize(const IGraphProfile* profile) override;
  Ort::Status Execute(Qnn_Tensor_t* inputs, uint32_t n_inputs,
                      Qnn_Tensor_t* outputs, uint32_t n_outputs,
                      const IGraphProfile* profile,
                      GraphExecutionResult& result) override;

 private:
  // SDK dependencies outlive graph and tensor objects without retaining a
  // backend manager. The context retains its native backend/device resources.
  std::shared_ptr<const qairt::Api> api_;
  std::shared_ptr<qairt::Context> qairt_context_;
  std::shared_ptr<qairt::Graph> qairt_graph_;
  std::unordered_map<uint32_t, qairt::Tensor> registered_tensors_;
  // Metadata is immutable after graph initialization. Execute is serialized by
  // QnnModel's per-graph mutex; only client buffers change between runs.
  std::vector<qairt::Tensor> input_tensors_;
  std::vector<qairt::Tensor> output_tensors_;
  bool io_metadata_initialized_ = false;
};
}  // namespace onnxruntime::qnn

#endif
