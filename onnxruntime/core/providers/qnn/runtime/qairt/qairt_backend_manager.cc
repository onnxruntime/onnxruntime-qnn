// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#ifdef USE_QAIRT_API

#include <stdexcept>
#include "core/providers/qnn/runtime/qairt/qairt_backend_manager.h"
#include "core/providers/qnn/runtime/qairt/qairt_type_convert.h"
#include "QairtCpp/QairtApi.hpp"
#include "QairtCpp/QairtBackend.hpp"
#include "QairtCpp/QairtContext.hpp"
#include "QairtCpp/QairtDevice.hpp"
#include "QairtCpp/QairtLog.hpp"

namespace onnxruntime::qnn {

namespace {

// SDK wrappers borrow their API table (see ApiType in QairtCpp/QairtApi.hpp).
// Owning a Context wrapper alone does not retain the API or its native backend
// and device dependencies. This bundle keeps those objects alive for the context.
// Members are destroyed in reverse order: device/backend before log, and API
// last so its function table and library remain available during teardown.
struct QairtContextResources {
  std::shared_ptr<qairt::Api> api;
  std::shared_ptr<qairt::Log> log;
  std::shared_ptr<qairt::Backend> backend;
  std::shared_ptr<qairt::Device> device;
  // Persistent-binary contexts borrow these bytes until context teardown completes.
  std::shared_ptr<std::vector<char>> persistent_binary;
};

}  // namespace

QairtBackendManager::QairtBackendManager(Config config) : config_(std::move(config)) {}
QairtBackendManager::~QairtBackendManager() = default;

Ort::Status QairtBackendManager::Setup(SetupFailure* failure) {
  std::lock_guard<std::mutex> lock(initialization_mutex_);
  if (failure != nullptr) {
    *failure = SetupFailure::None;
  }
  if (qairt_backend_) {
    return Ort::Status();
  }

  try {
    qairt_api_ = std::make_shared<qairt::Api>(config_.backend_lib_path.c_str());
  } catch (const std::exception& e) {
    if (failure != nullptr) {
      *failure = SetupFailure::LibraryLoad;
    }
    return MAKE_EP_FAIL(("Unable to load QAIRT backend " + config_.backend_lib_path + ": " + e.what()).c_str());
  }

  try {
    auto log = qairt_api_->makeShared<qairt::Log>(static_cast<QairtLog_CallbackFn_t>(nullptr), QAIRT_LOG_LEVEL_WARN);
    auto backend_config = CreateBackendConfiguration();
    std::shared_ptr<qairt::Backend> backend;
    if (backend_config) {
      backend = qairt_api_->makeShared<qairt::Backend>(*log, *backend_config);
    } else {
      backend = qairt_api_->makeShared<qairt::Backend>(*log);
    }
    auto device_config = CreateDeviceConfiguration();
    std::shared_ptr<qairt::Device> device;
    if (device_config) {
      device = qairt_api_->makeShared<qairt::Device>(*log, *device_config);
    }
    qairt_log_ = std::move(log);
    qairt_backend_ = std::move(backend);
    qairt_device_ = std::move(device);
    return Ort::Status();
  } catch (const std::exception& e) {
    // Local SDK objects have been destroyed before releasing their API.
    qairt_api_.reset();
    if (failure != nullptr) {
      *failure = SetupFailure::BackendInitialization;
    }
    return MAKE_EP_FAIL(("Failed to initialize QAIRT backend " + config_.backend_lib_path + ": " + e.what()).c_str());
  }
}

qairt::Api& QairtBackendManager::GetApi() {
  if (!qairt_api_) {
    throw std::logic_error("QAIRT Setup must complete before API access.");
  }
  return *qairt_api_;
}

qairt::Backend& QairtBackendManager::GetBackend() {
  if (!qairt_backend_) {
    throw std::logic_error("QAIRT Setup must complete before backend access.");
  }
  return *qairt_backend_;
}

std::shared_ptr<const qairt::Api> QairtBackendManager::GetSharedApi() {
  GetApi();  // Preserve the setup precondition for all API accessors.
  return qairt_api_;
}

std::shared_ptr<qairt::Context> QairtBackendManager::RetainContextResources(
    qairt::Context context, std::shared_ptr<std::vector<char>> persistent_binary) {
  // Emitters and CachedGraph records can retain the context after this manager
  // is destroyed. Copy SDK ownership into a bundle captured by the context's
  // deleter, so the context's lifetime remains independent of the manager.
  auto resources = std::make_shared<QairtContextResources>(QairtContextResources{
      qairt_api_, qairt_log_, qairt_backend_, qairt_device_, std::move(persistent_binary)});

  // The shared_ptr stores the deleter and its captured SDK dependencies.
  // When the last context owner releases it, the deleter destroys Context
  // while the bundle is still alive. This keeps the SDK function table and
  // any borrowed binary storage valid throughout Context's destructor.
  return std::shared_ptr<qairt::Context>(
      new qairt::Context(std::move(context)),
      [resources = std::move(resources)](qairt::Context* value) { delete value; });
}

std::shared_ptr<qairt::Context> QairtBackendManager::GetContext() {
  std::lock_guard<std::mutex> lock(initialization_mutex_);
  if (!qairt_backend_) {
    throw std::logic_error("QAIRT Setup must complete before context creation.");
  }
  if (!qairt_context_) {
    auto config = CreateContextConfiguration();
    const auto device = qairt_device_ ? qairt::ApiTypeRef<const qairt::Device&>(*qairt_device_)
                                      : qairt::ApiTypeRef<const qairt::Device&>{};
    qairt_context_ = RetainContextResources(qairt_backend_->createContext(device, *config));
  }
  return qairt_context_;
}

std::shared_ptr<const qairt::BackendConfiguration> QairtBackendManager::CreateBackendConfiguration() {
  GetApi();
  return nullptr;
}

std::shared_ptr<const qairt::DeviceConfiguration> QairtBackendManager::CreateDeviceConfiguration() {
  GetApi();
  return nullptr;
}

std::shared_ptr<const qairt::ContextConfiguration> QairtBackendManager::CreateContextConfiguration() {
  return GetApi().makeShared<qairt::ContextConfiguration>();
}

Ort::Status QairtBackendManager::ValidateOp(const Qnn_OpConfig_t& op) {
  try {
    RETURN_IF(!qairt_api_ || !qairt_backend_, "QAIRT Setup must complete before operation validation.");
    qairt::OpConfig converted;
    RETURN_IF_ERROR(qairt_convert::FromQnnOpConfig(op, *qairt_api_, converted));
    qairt_backend_->validateOpConfig(converted);
    return Ort::Status();
  } catch (const std::exception& e) {
    return MAKE_EP_FAIL(e.what());
  }
}

Ort::Status QairtBackendManager::ExportContext(std::vector<unsigned char>& buffer) {
  try {
    RETURN_IF(!qairt_context_, "QAIRT context has not been created.");
    buffer.resize(qairt_context_->getBinarySize());
    if (!buffer.empty()) {
      buffer.resize(qairt_context_->getBinary(buffer.data(), buffer.size()));
    }
    return Ort::Status();
  } catch (const std::exception& e) {
    buffer.clear();
    return MAKE_EP_FAIL(e.what());
  }
}
}  // namespace onnxruntime::qnn

#endif
