// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef USE_QAIRT_API

#include <memory>
#include <mutex>
#include "HTP/QnnHtpDevice.h"
#include <string>
#include <vector>
#include "core/providers/qnn/runtime/interfaces/backend_manager_interface.h"
#include "core/providers/qnn/builder/qnn_def.h"

namespace qairt {
class Api;
class Log;
class Backend;
class BackendConfiguration;
class Device;
class DeviceConfiguration;
class Context;
class ContextConfiguration;
class Profile;
}  // namespace qairt
namespace onnxruntime::qnn {

// Owns only QAIRT C++ objects. No QNN function table or C backend handles.
// Accelerator-specific behavior (HTP, GPU, future LPAI) should be composed as
// focused QAIRT extension services instead of adding it to IBackendManager.
class QairtBackendManager final : public IBackendManager {
 public:
  // Plain initialization settings. Setup loads the API and initializes the backend.
  struct Config {
    std::string backend_lib_path;
    QnnBackendType backend_type = QnnBackendType::HTP;
    QnnHtpDevice_Arch_t htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
    uint32_t soc_model = 0;
  };

  explicit QairtBackendManager(Config config);
  ~QairtBackendManager();
  QairtBackendManager(const QairtBackendManager&) = delete;
  QairtBackendManager& operator=(const QairtBackendManager&) = delete;

  struct CachedGraph {
    std::shared_ptr<qairt::Context> context;
    std::unique_ptr<GraphInfo> info;
  };
  Ort::Status LoadContext(std::vector<char>& buffer, std::vector<CachedGraph>& graphs, qairt::Profile* profile = nullptr);
  std::string GetSdkVersion();
  enum class SetupFailure { None,
                            LibraryLoad,
                            BackendInitialization };
  Ort::Status Setup(SetupFailure* failure = nullptr);
  Ort::Status ValidateOp(const Qnn_OpConfig_t& op) override;
  Ort::Status ExportContext(std::vector<unsigned char>& buffer);
  std::string GetSystemLibraryPath() const;
  // Setup must succeed before publishing the manager to graph/profile callers.
  // Only Setup and lazy context creation may run concurrently during initialization.
  qairt::Api& GetApi();
  std::shared_ptr<const qairt::Api> GetSharedApi();
  qairt::Backend& GetBackend();
  std::shared_ptr<qairt::Context> GetContext();
  const std::shared_ptr<qairt::Device>& GetDevice() const { return qairt_device_; }
  BackendRuntimeKind GetRuntimeKind() const override { return BackendRuntimeKind::Qairt; }
  QnnBackendType GetBackendType() const override { return config_.backend_type; }
  QnnHtpDevice_Arch_t GetHtpArch() const override { return config_.htp_arch; }
  uint32_t GetSocModel() const override { return config_.soc_model; }

 private:
  // Placeholders for native settings built with the API initialized by Setup. Null results
  // preserve the default backend and avoid creating an explicit device.
  std::shared_ptr<const qairt::BackendConfiguration> CreateBackendConfiguration();
  std::shared_ptr<const qairt::DeviceConfiguration> CreateDeviceConfiguration();
  // Native configuration is created lazily with the API established by Setup.
  std::shared_ptr<const qairt::ContextConfiguration> CreateContextConfiguration();
  // Returns shared ownership of a context together with its SDK dependencies:
  // API, backend, device, log, and optional borrowed binary storage.
  // These remain valid through SDK context teardown, even if the manager has
  // already been destroyed. See the deleter and resource bundle in the implementation.
  std::shared_ptr<qairt::Context> RetainContextResources(
      qairt::Context context, std::shared_ptr<std::vector<char>> persistent_binary = nullptr);

  // Declare the API before dependent SDK objects so it remains alive during teardown.
  std::shared_ptr<qairt::Api> qairt_api_;
  Config config_;
  // Initialization is serialized; inference never holds this mutex.
  std::mutex initialization_mutex_;
  std::shared_ptr<qairt::Log> qairt_log_;
  std::shared_ptr<qairt::Backend> qairt_backend_;
  std::shared_ptr<qairt::Device> qairt_device_;
  std::shared_ptr<qairt::Context> qairt_context_;
};
}  // namespace onnxruntime::qnn

#endif
