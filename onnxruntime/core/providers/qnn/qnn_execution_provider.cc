// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License

#include "core/providers/qnn/qnn_execution_provider.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <evntrace.h>
#endif

#include "HTP/QnnHtpGraph.h"

#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/qnn_ep_profiler.h"
#include "core/providers/qnn/qnn_provider_factory.h"
#include "core/providers/qnn/shared_context.h"
#include "core/providers/qnn/qnn_allocator.h"
#include "core/providers/qnn/builder/ep_context_io_dispatch.h"
#include "core/providers/qnn/builder/op_tracing/qnn_op_tracing.h"
#include "core/providers/qnn/runtime/qnn/qnn_backend_manager.h"
#ifdef USE_QAIRT_API
#include "core/providers/qnn/runtime/qairt/qairt_backend_manager.h"
#include "core/providers/qnn/runtime/qairt/qairt_profiling_manager.h"
#endif
#include "core/providers/qnn/builder/qnn_ep_input_graph_dumper.h"
#include "core/providers/qnn/builder/qnn_ep_sanitize_utils.h"
#include "core/providers/qnn/genie/genie_backend_manager.h"
#include "core/providers/qnn/builder/qnn_configs_helper.h"
#include "core/providers/qnn/builder/qnn_htp_graph_configs.h"
#include "core/providers/qnn/builder/qnn_model.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_thread_pool.h"
#include "core/providers/qnn/builder/op_package/op_package_parser.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/cache_compatibility/qnn_cache_compatibility_info.h"
#include "core/providers/qnn/cache_compatibility/qnn_cache_compatibility_manager.h"
#include "core/providers/qnn/htp_usr_drv_utils.h"
#include "core/providers/qnn/op_affinity/qnn_op_affinity_map.h"
#include "core/providers/qnn/builder/qdq_node_group_selector.h"
#include "core/providers/qnn/qnn_ep_partition_utils.h"
#include "core/providers/qnn/soc_utility/soc_utils.h"

// Forward declarations for NodeUnit-related classes
namespace onnxruntime {

#ifdef USE_QAIRT_API
struct QairtBackendSelection {
  std::string library_path;
  qnn::QnnBackendType backend_type;
};

static std::optional<QairtBackendSelection> ResolveQairtBackend(const std::string& backend_path) {
  const auto backend_type = InferBackendTypeFromPath(backend_path);
  if (!backend_type.has_value()) {
    return std::nullopt;
  }

  std::filesystem::path qairt_path(backend_path);
  switch (*backend_type) {
    case qnn::QnnBackendType::CPU:
      qairt_path.replace_filename(MakeSharedLibraryPath("QairtCpu"));
      break;
    case qnn::QnnBackendType::GPU:
      qairt_path.replace_filename(MakeSharedLibraryPath("QairtGpu"));
      break;
    case qnn::QnnBackendType::HTP:
      qairt_path.replace_filename(MakeSharedLibraryPath("QairtHtp"));
      break;
    default:
      return std::nullopt;
  }

  return QairtBackendSelection{qairt_path.string(), *backend_type};
}
#endif

// Creates `dir` (and any missing parents) and verifies it is writable by
// round-tripping a small probe file. Returns true on success. On failure,
// logs a WARNING tagged with `feature_name` so callers can disable the
// associated feature flag with a clear log trail. Used by every
// QNN-EP-side dump option whose output is written incrementally during
// session run (so a non-writable directory should disable the feature at
// session-start rather than mid-inference).
static bool ProbeDumpDirectoryWritable(const std::string& dir,
                                       const std::string& feature_name,
                                       const Ort::Logger& logger) {
  std::filesystem::path probe_dir(dir);
  std::error_code ec;
  std::filesystem::create_directories(probe_dir, ec);
  if (ec) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                (feature_name + " directory could not be created: " + probe_dir.string() +
                 " (" + ec.message() + "); the feature will be disabled.")
                    .c_str());
    return false;
  }
  std::filesystem::path probe_file = probe_dir / ".qnn_ep_dump_probe";
  bool ok = false;
  {
    std::ofstream ofs(probe_file);
    ok = ofs.is_open() && (ofs << "1").good();
  }
  std::filesystem::remove(probe_file, ec);
  if (!ok) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                (feature_name + " directory not writable: " + probe_dir.string() +
                 "; the feature will be disabled.")
                    .c_str());
    return false;
  }
  return true;
}

#ifdef _WIN32
static qnn::ProfilingLevel GetProfilingLevelFromETWLevel(unsigned char level, const Ort::Logger& logger) {
  std::string level_string = std::to_string(static_cast<int>(level));
  if (level == 5) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_INFO,
                ("Overriding profiling to basic based on ETW level: " + level_string).c_str());
    return qnn::ProfilingLevel::BASIC;
  } else if (level < 5) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_INFO,
                ("QNN Profiler ETW level not supported below level 5. Level: " + level_string).c_str());
    return qnn::ProfilingLevel::OFF;
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_INFO,
                ("Overriding profiling to detailed based on ETW level: " + level_string).c_str());
    return qnn::ProfilingLevel::DETAILED;
  }
}
#endif  // defined(_WIN32)

std::unique_ptr<qnn::QnnSerializerConfig> QnnEp::InitQnnSerializerConfig() const {
  // Enable use of QNN Saver if the user provides a path the QNN Saver backend library.
  if (!options_.qnn_saver_path.empty()) {
    return qnn::QnnSerializerConfig::CreateSaver(options_.qnn_saver_path);
  }

  if (options_.dump_qnn_ir_dlc) {
    return qnn::QnnSerializerConfig::CreateIr(options_.qnn_ir_backend_path, options_.dump_qnn_ir_dlc_dir);
  }

  return nullptr;
}

QnnEp::QnnEp(const QnnEpFactory& factory,
             const std::string& name,
             const OrtSessionOptions& session_options,
             const OrtLogger* logger)
    : OrtEp{},
      ApiPtrs{static_cast<const ApiPtrs&>(factory)},
      factory_{factory},
      name_{name},
      logger_{Ort::Logger(logger)},
      session_options_{session_options} {
  ort_version_supported = ORT_API_VERSION;  // set to the ORT version we were compiled with.
  GetName = GetNameImpl;
  GetCapability = GetCapabilityImpl;
  Compile = CompileImpl;
  ReleaseNodeComputeInfos = ReleaseNodeComputeInfosImpl;
  GetPreferredDataLayout = GetPreferredDataLayoutImpl;
  ShouldConvertDataLayoutForOp = ShouldConvertDataLayoutForOpImpl;
  OnRunStart = OnRunStartImpl;
  OnRunEnd = OnRunEndImpl;
  CreateAllocator = CreateAllocatorImpl;
  SetDynamicOptions = SetDynamicOptionsImpl;
  GetCompiledModelCompatibilityInfo = GetCompiledModelCompatibilityInfoImpl;
#if QNN_ORT_EP_PROFILING_API_ENABLED
  CreateProfiler = CreateProfilerImpl;
#endif

  // Parse all session options. Throws on an invalid option or combination of options.
  options_ = ParseQnnEpOptions(ort_api, session_options_, name_, logger_);

  std::unique_ptr<qnn::QnnSerializerConfig> qnn_serializer_config = InitQnnSerializerConfig();

  // separate out the profiling level for ETW in case it gets disabled later when we extract the events
  // set to invalid to indicate that ETW is no enabled when we setup QNN
  qnn::ProfilingLevel profiling_level_etw = qnn::ProfilingLevel::INVALID;

#ifdef _WIN32
  auto& provider = qnn::QnnTelemetry::Instance();
  if (provider.IsEnabled()) {
    auto level = provider.Level();
    auto keyword = provider.Keyword();
    if ((keyword & static_cast<uint64_t>(qnn::ORTTraceLoggingKeyword::Profiling)) != 0) {
      if (level != 0) {
        profiling_level_etw = GetProfilingLevelFromETWLevel(level, logger_);
      }
    }
  }
#endif  // defined(_WIN32)

  if (options_.enable_file_mapped_weights && !rpcmem_library_) {
    // Attempt to init rpcmem_library_ if needed. If this fails, then
    // disable file mapped weights and proceed with normal operation
    std::string rpcmem_error;
    rpcmem_library_ = qnn::RpcMemLibraryManager::GetOrCreate(rpcmem_error);
    if (rpcmem_library_ == nullptr) {
      ORT_CXX_LOG(logger_,
                  ORT_LOGGING_LEVEL_WARNING,
                  ("Unable to load RPCMem library: " + rpcmem_error + " - Disabling file mapped weights.").c_str());
      options_.enable_file_mapped_weights = false;
    }
  }

  if (options_.dump_json_qnn_graph && !options_.json_qnn_graph_dir.empty()) {
    if (ProbeDumpDirectoryWritable(options_.json_qnn_graph_dir, "QNN JSON graph dump", logger_)) {
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO, ("JSON graphs directory: " + options_.json_qnn_graph_dir).c_str());
    } else {
      options_.dump_json_qnn_graph = false;
    }
  }

  if (options_.enable_framework_op_trace) {
    if (options_.framework_op_trace_dir.empty()) {
      options_.framework_op_trace_dir = std::filesystem::current_path().string();
    }
    // Probe writability up-front. A non-writable path (read-only Android mount,
    // read-only network share, missing parent permissions) would otherwise only
    // surface as a WARNING after the entire compile + in-memory trace build
    // finishes. Disabling tracing here lets us skip all the per-graph collection
    // work when the trace can never be written.
    if (ProbeDumpDirectoryWritable(options_.framework_op_trace_dir,
                                   "Framework op trace",
                                   logger_)) {
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO,
                  ("Framework op tracing enabled. Output dir: " + options_.framework_op_trace_dir).c_str());
    } else {
      options_.enable_framework_op_trace = false;
    }
  }

  if (options_.dump_qnn_ep_input_graph) {
    // An unset/empty dump directory falls back to the current working directory so the option is
    // usable without a separate path config.
    if (options_.dump_qnn_ep_input_graph_dir.empty()) {
      options_.dump_qnn_ep_input_graph_dir = std::filesystem::current_path().string();
    }

    // Probe writability up-front so a non-writable path disables the feature
    // before the per-graph walk runs.
    if (ProbeDumpDirectoryWritable(options_.dump_qnn_ep_input_graph_dir,
                                   "QNN EP input graph dump",
                                   logger_)) {
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO,
                  ("QNN EP input graph dump enabled. Output dir: " + options_.dump_qnn_ep_input_graph_dir).c_str());
    } else {
      options_.dump_qnn_ep_input_graph = false;
    }
  }

#ifdef USE_QAIRT_API
  const auto backend_filename = std::filesystem::path(options_.backend_path).filename().string();
  const bool requires_qnn_backend = qnn_serializer_config || backend_filename == kDefaultIrBackendPath ||
                                    backend_filename == kDefaultSaverBackendPath ||
                                    backend_filename == MakeSharedLibraryPath("QnnMockSSR");
  const auto qairt_selection = requires_qnn_backend ? std::nullopt : ResolveQairtBackend(options_.backend_path);
  if (qairt_selection.has_value()) {
    qairt_backend_manager_ = std::make_shared<qnn::QairtBackendManager>(
        qnn::QairtBackendManager::Config{qairt_selection->library_path,
                                         qairt_selection->backend_type,
                                         options_.htp_arch,
                                         options_.soc_model});
    backend_manager_ = qairt_backend_manager_;
    qairt_profiling_manager_ = std::make_shared<qnn::QairtProfilingManager>(
        qairt_backend_manager_, options_.profiling_level, options_.profiling_file_path, options_.enable_framework_op_trace);
    // Unsupported session requests are checked before creating any SDK resources.
    qairt_requires_shared_memory_ =
        options_.model_settings.htp_shared_memory || options_.enable_dx12_shared_memory_allocator;
    qairt_has_op_packages_ = !options_.op_packages.empty();
    // Capability failures can be treated as CPU fallback by ORT. Reject
    // unsupported explicit session options while creating the EP instead.
    Ort::ThrowOnError(ValidateQairtProviderOptions());
  } else
#endif
  {
    // For context binary generation with weight sharing enabled, use the QnnBackendManager from the shared context if it exists
    // so that all graphs from later sessions will be compiled into the same QNN context. Keep the result from a single lookup:
    // another session may clear the singleton, but this session must retain the manager it adopted.
    const bool use_shared_backend_mgr =
        ((options_.context_cache_enabled && options_.share_ep_contexts) || options_.htp_share_resource_optimization);
    const auto shared_qnn_backend_manager = SharedContext::GetInstance().GetSharedQnnBackendManager();
    const bool reusing_shared_backend_manager = use_shared_backend_mgr && shared_qnn_backend_manager != nullptr;
    if (reusing_shared_backend_manager) {
      qnn_backend_manager_ = shared_qnn_backend_manager;
    } else {
      qnn_backend_manager_ = qnn::QnnBackendManager::Create(
          qnn::QnnBackendManagerConfig{options_.backend_path,
                                       profiling_level_etw,
                                       options_.profiling_level,
                                       options_.profiling_file_path,
                                       options_.context_priority,
                                       std::move(qnn_serializer_config),
                                       options_.device_id,
                                       options_.htp_graph_configs.htp_num_cores,
                                       options_.htp_arch,
                                       options_.soc_model,
                                       options_.op_packages,
                                       options_.skip_qnn_version_check,
                                       options_.enable_framework_op_trace,
                                       options_.skip_backend_op_validation,
                                       options_.htp_reused_io_limit_mb,
                                       options_.enable_htp_cross_device_prepare,
                                       options_.htp_context_init_acceleration},
          static_cast<const ApiPtrs&>(*this), logger_);
    }
    backend_manager_ = qnn_backend_manager_;

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64))
    retain_compiler_backend_ = options_.prepare_only && options_.enable_htp_cross_device_prepare &&
                               !options_.enable_multi_soc_ep_context && !options_.share_ep_contexts &&
                               !options_.htp_share_resource_optimization;
    if (options_.enable_htp_cross_device_prepare && !reusing_shared_backend_manager) {
      qnn_backend_manager_->SetHostBackendAnchor(factory_.GetCompilerBackend());
    }
#endif

    // Initialize compatibility manager with backend manager.
    qnn_cache_compatibility_manager_ = std::make_shared<qnn::QnnCacheCompatibilityManager>(qnn_backend_manager_.get());

    // Choose EP allocator. Must be done after creating the backend manager.
    if (options_.model_settings.htp_shared_memory) {
      // RPCMEM is only needed by an inference session using the shared memory allocator.
      // A context-generation session only needs to preserve the MEMHANDLE graph I/O contract.
      if (!options_.context_cache_enabled) {
        std::string rpcmem_error;
        rpcmem_library_ = qnn::RpcMemLibraryManager::GetOrCreate(rpcmem_error);
        if (rpcmem_library_ == nullptr) {
          const std::string message =
              "Unable to load RPCMEM for HTP shared memory allocator: " + rpcmem_error;
          LOG_AND_THROW_ERROR(logger_, message.c_str());
        } else {
          qnn_allocator_type_ = qnn::QnnAllocatorType::HTP_SHARED;
        }
      } else {
        ORT_CXX_LOGF(logger_,
                     ORT_LOGGING_LEVEL_INFO,
                     "Context cache is enabled in this session (via %s); the HTP shared memory allocator will be "
                     "disabled as no allocations are expected to be made.",
                     kOrtSessionOptionEpContextEnable);
      }
    }

    static const std::string QNN_DX12_SHARED_MEMORY_ALLOCATOR_ENABLED = "enable_dx12_shared_memory_allocator";
    if (options_.enable_dx12_shared_memory_allocator) {
      if (qnn_allocator_type_ != qnn::QnnAllocatorType::NONE) {
        ORT_CXX_LOGF(logger_,
                     ORT_LOGGING_LEVEL_WARNING,
                     "QNN allocator already set to type: %s. Option '%s' will be ignored.",
                     qnn::QnnAllocatorTypeToString(qnn_allocator_type_).data(),
                     QNN_DX12_SHARED_MEMORY_ALLOCATOR_ENABLED.c_str());
      } else {
        if (qnn_backend_manager_->IsDx12SharedMemoryAllocatorSupported()) {
          qnn_allocator_type_ = qnn::QnnAllocatorType::DX12_SHARED;
        } else {
          ORT_CXX_LOGF(logger_,
                       ORT_LOGGING_LEVEL_WARNING,
                       "Dx12SharedMemoryAllocator was requested, but it is not supported.");
        }
      }
    }

    if (reusing_shared_backend_manager) {
      const auto shared_allocator_type = qnn_backend_manager_->GetQnnAllocatorType();
      if (shared_allocator_type != qnn_allocator_type_) {
        const std::string message =
            "Cannot share QNN backend manager with a different shared-memory allocator mode. "
            "The existing shared manager uses '" +
            std::string{qnn::QnnAllocatorTypeToString(shared_allocator_type)} +
            "', but this session requested '" +
            std::string{qnn::QnnAllocatorTypeToString(qnn_allocator_type_)} + "'.";
        LOG_AND_THROW_ERROR(logger_, message.c_str());
      }

      // Update the shared manager only after all compatibility checks pass. If
      // construction fails, it must keep the logger owned by the existing session.
      qnn_backend_manager_->ResetLogger(logger_);
    } else {
      // An allocator mode belongs to the QNN context. A manager that is later
      // shared must retain this first session's mode instead of allowing a
      // subsequent session to overwrite it.
      qnn_backend_manager_->SetQnnAllocatorType(qnn_allocator_type_);

      // Publish only after fixing the allocator mode so later sessions can reuse it.
      if (options_.htp_share_resource_optimization) {
        SharedContext::GetInstance().SetSharedQnnBackendManager(qnn_backend_manager_);
      }
    }
    // Clear the singleton only after allocator compatibility and logger ownership are settled.
    // Async context callbacks retain the initiating manager and do not depend on this shared slot.
    if (options_.stop_share_ep_contexts) {
      SharedContext::GetInstance().ResetSharedQnnBackendManager();
    }
    if (qnn_allocator_type_ != qnn::QnnAllocatorType::NONE) {
      ORT_CXX_LOGF(logger_,
                   ORT_LOGGING_LEVEL_VERBOSE,
                   "QNN allocator set to type: %s.",
                   qnn::QnnAllocatorTypeToString(qnn_allocator_type_).data());
    }

#if defined(_WIN32)
    if (qnn::QnnTelemetry::SupportsETW()) {
      auto& etwRegistrationManager = qnn::QnnTelemetry::Instance();
      // Register callback for ETW capture state (rundown)
      callback_ETWSink_provider_ = qnn::QnnTelemetry::EtwInternalCallback(
          [&etwRegistrationManager, this](
              LPCGUID SourceId,
              ULONG IsEnabled,
              UCHAR Level,
              ULONGLONG MatchAnyKeyword,
              ULONGLONG MatchAllKeyword,
              PEVENT_FILTER_DESCRIPTOR FilterData,
              PVOID CallbackContext) {
            ORT_UNUSED_PARAMETER(SourceId);
            ORT_UNUSED_PARAMETER(MatchAnyKeyword);
            ORT_UNUSED_PARAMETER(MatchAllKeyword);
            ORT_UNUSED_PARAMETER(FilterData);
            ORT_UNUSED_PARAMETER(CallbackContext);

            if (IsEnabled == EVENT_CONTROL_CODE_ENABLE_PROVIDER) {
              if ((MatchAnyKeyword & static_cast<ULONGLONG>(qnn::ORTTraceLoggingKeyword::Logs)) != 0) {
                auto ortETWSeverity = etwRegistrationManager.MapLevelToOrtLoggingLevel();
                (void)qnn_backend_manager_->ResetQnnLogLevel(ortETWSeverity);
              }
              if ((MatchAnyKeyword & static_cast<ULONGLONG>(qnn::ORTTraceLoggingKeyword::Profiling)) != 0) {
                if (Level != 0) {
                  // Commenting out Dynamic QNN Profiling for now
                  // There seems to be a crash in 3rd party QC QnnHtp.dll with this.
                  // Repro Scenario - start ETW tracing prior to session creation.
                  //    Then disable/enable ETW Tracing with the code below uncommented a few times
                  // auto profiling_level_etw = GetProfilingLevelFromETWLevel(Level);
                  // (void)qnn_backend_manager_->GetProfilingManager().SetProfilingLevelETW(profiling_level_etw, logger_);
                  //
                  // NOTE(1/2/2025): It is possible that the above was not working in part because it is using the
                  // *logging ETW* subsystem to modify profiling, which should use an entirely different
                  // ETW provider (see QnnTelemetry). Should add callbacks for profiling to the QnnTelemetry ETW provider.
                }
              }
            }

            if (IsEnabled == EVENT_CONTROL_CODE_DISABLE_PROVIDER) {
              // (void)qnn_backend_manager_->GetProfilingManager().SetProfilingLevelETW(qnn::ProfilingLevel::INVALID,
              //                                                                        logger_);
              (void)qnn_backend_manager_->ResetQnnLogLevel(std::nullopt);
            }
          });
      etwRegistrationManager.RegisterInternalCallback(callback_ETWSink_provider_);
    }
#endif
  }

  // Owns the EPContext callbacks resolved from session_options; no-op stub if the runtime
  // does not support EPContext encryption (see EpContextIoDispatch for the capability check).
  io_dispatch_ = std::make_unique<qnn::EpContextIoDispatch>(session_options_,
                                                            runtime_capabilities,
                                                            &logger_);

  // A callback session may initialize a manager later reused by native sessions.
  // Preserve the setup option; the manager decides mapping per load.
  if (options_.enable_file_mapped_weights && io_dispatch_->HasReadCallback()) {
    ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_WARNING,
                "EPContext read callback registered; disabling file mapping for this session.");
  }
}

QnnEp::~QnnEp() {
  if (qnn_backend_manager_) {
    auto thread_id = std::this_thread::get_id();
    qnn_backend_manager_->RemovePerThreadHtpPowerConfigMapping(thread_id);
    // NOTE: do NOT tear down the release timer here. The QnnBackendManager may be
    // shared across sessions (options_.htp_share_resource_optimization/weight sharing);
    // killing the timer on the first session's destruction would break the others.
    // The timer is released with the manager itself (QnnBackendManager::ReleaseResources).
    std::lock_guard<std::mutex> lock(config_id_mutex_);
    if (htp_power_config_id_.has_value()) {
      // Drop this id from the (possibly still-live shared) timer's boosted set
      // before destroying it, so the timer never relaxes a destroyed id.
      qnn_backend_manager_->DropBoostedPowerConfigId(*htp_power_config_id_);
      qnn_backend_manager_->DestroyHtpPowerConfigId(*htp_power_config_id_);
    }
  }

  // Explicitly clear the QNN models map to ensure proper cleanup
  if (!qnn_models_.empty()) {
    qnn_models_.clear();
  }

#if defined(_WIN32)
  // // Clean up ETW callback if registered
  if (callback_ETWSink_provider_) {
    if (qnn::QnnTelemetry::SupportsETW()) {
      auto& etwRegistrationManager = qnn::QnnTelemetry::Instance();
      etwRegistrationManager.UnregisterInternalCallback(callback_ETWSink_provider_);
      callback_ETWSink_provider_ = nullptr;
    }
  }
#endif
}

const char* ORT_API_CALL QnnEp::GetNameImpl(const OrtEp* this_ptr) noexcept {
  const auto* qnn_ep = static_cast<const QnnEp*>(this_ptr);
  return qnn_ep->name_.c_str();
}

#if QNN_ORT_EP_PROFILING_API_ENABLED
/*static*/
OrtStatus* ORT_API_CALL QnnEp::CreateProfilerImpl(OrtEp* this_ptr,
                                                  OrtEpProfilerImpl** profiler) noexcept {
  *profiler = nullptr;
  auto* ep = static_cast<QnnEp*>(this_ptr);
#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    return ep->CreateQairtProfiler(profiler);
  }
#endif
  if (!ep->qnn_backend_manager_) {
    return nullptr;
  }

  try {
    auto qnn_profiler = std::make_unique<qnn::QnnEpProfiler>(
        ep->ep_api, ep->ort_api, ep->logger_, ep->qnn_backend_manager_->GetProfilingManager());
    // ORT owns the returned profiler and releases it via ReleaseImpl.
    *profiler = qnn_profiler.release();
    return nullptr;
  } catch (const std::exception& e) {
    return ep->ort_api.CreateStatus(ORT_FAIL, e.what());
  } catch (...) {
    return ep->ort_api.CreateStatus(ORT_FAIL, "QnnEpProfiler: unknown exception");
  }
}
#endif

// Logs information about the supported/unsupported nodes.
static void LogNodeSupport(const Ort::Logger& logger,
                           const qnn::IQnnNodeGroup& qnn_node_group,
                           const Ort::Status& support_status) {
  size_t num_nodes = 0;
  std::ostringstream oss;
  for (const OrtNodeUnit* node_unit : qnn_node_group.GetNodeUnits()) {
    for (const OrtNode* node : node_unit->GetAllNodesInGroup()) {
      Ort::ConstNode const_node(node);
      size_t node_id = const_node.GetId();
      const std::string& op_type = const_node.GetOperatorType();
      const std::string& name = const_node.GetName();

      oss << "\tOperator type: " << op_type
          << " Node name: " << name
          << " Node index: " << node_id << std::endl;
      num_nodes += 1;
    }
  }
  if (!support_status.IsOK()) {
    oss << "\tREASON : " << support_status.GetErrorMessage() << std::endl;
  }

  std::string msg = std::string((support_status.IsOK() ? "Validation PASSED " : "Validation FAILED ")) +
                    "for " + std::to_string(num_nodes) +
                    " nodes in " + std::string(qnn_node_group.Type()) +
                    " (" + qnn_node_group.GetTargetNodeUnit()->OpType() + ") :\n" +
                    oss.str();
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, msg.c_str());
  if (!support_status.IsOK()) {
    // One-line WARNING summary so unsupported groups are visible at default log levels
    // (full member list stays VERBOSE-only).
    Ort::ConstNode target_node(&qnn_node_group.GetTargetNodeUnit()->GetNode());
    const std::string warn_msg = std::string("QNN EP does not support ") +
                                 std::string(qnn_node_group.Type()) + " for " +
                                 std::string(target_node.GetOperatorType()) + " node '" +
                                 std::string(target_node.GetName()) + "': " +
                                 support_status.GetErrorMessage();
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, warn_msg.c_str());
  }
}

OrtStatus* QnnEp::GetSupportedNodes(const OrtGraph* graph,
                                    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_unit_map,
                                    const size_t node_unit_size,
                                    std::vector<const OrtNode*>& supported_nodes,
                                    std::vector<qnn::UnsupportedNodeInfo>& unsupported_nodes) const {
  size_t num_graph_inputs = 0;
  size_t num_graph_outputs = 0;
  RETURN_IF_NOT_NULL(ort_api.Graph_GetNumInputs(graph, &num_graph_inputs));
  RETURN_IF_NOT_NULL(ort_api.Graph_GetNumOutputs(graph, &num_graph_outputs));

  std::vector<const OrtValueInfo*> graph_inputs(num_graph_inputs);
  std::vector<const OrtValueInfo*> graph_outputs(num_graph_outputs);
  RETURN_IF_NOT_NULL(ort_api.Graph_GetInputs(graph, graph_inputs.data(), graph_inputs.size()));
  RETURN_IF_NOT_NULL(ort_api.Graph_GetOutputs(graph, graph_outputs.data(), graph_outputs.size()));

  // Util function that initializes name vector and index map for graph inputs/outputs.
  auto init_input_output_info = [&](std::vector<std::string>& names,
                                    std::unordered_map<std::string, size_t>& index_map,
                                    const std::vector<const OrtValueInfo*>& inouts) {
    for (size_t idx = 0; idx < inouts.size(); ++idx) {
      const char* name = nullptr;
      auto lambda_status = ort_api.GetValueInfoName(inouts[idx], &name);
      if (lambda_status != nullptr) {
        ort_api.ReleaseStatus(lambda_status);
        return;  // Skip on error
      }
      names.push_back(name);
      index_map.emplace(name, idx);
    }
  };

  // Note that ort_api.GraphGetInputs includes initializers that are included in the list of graph inputs but
  // in previous non-ABI, graph_viewer.GetInputs does not include them. Fortunately, this index map is only used in
  // QnnModelWrapper::GetTensorType to determine APP_WRITE tensor type. Since STATIC tensor type is checked before
  // APP_WRITE in current implementation, there should be no impact including initializers here.
  qnn::GraphInputOutputInfo model_inputs;
  init_input_output_info(model_inputs.names, model_inputs.indices, graph_inputs);

  qnn::GraphInputOutputInfo model_outputs;
  init_input_output_info(model_outputs.names, model_outputs.indices, graph_outputs);

  auto wrapper = std::make_unique<qnn::QnnModelWrapper>(*graph,
                                                        static_cast<const ApiPtrs&>(*this),
                                                        logger_,
                                                        *backend_manager_,
                                                        model_inputs,
                                                        model_outputs,
                                                        options_.model_settings,
                                                        &tensor_name_overrides_,
                                                        /*op_trace_collector=*/nullptr,
                                                        /*is_post_layout_transform=*/is_post_layout_transform_);
  auto& qnn_model_wrapper = *wrapper;

  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> qnn_node_groups;
  qnn_node_groups.reserve(node_unit_size);

  Ort::Status qnn_status = qnn::GetQnnNodeGroups(qnn_node_groups, qnn_model_wrapper, node_unit_map, node_unit_size, logger_);
  if (!qnn_status.IsOK()) {
    return qnn_status.release();
  }

  for (const std::unique_ptr<qnn::IQnnNodeGroup>& qnn_node_group : qnn_node_groups) {
    Ort::Status support_status = qnn_node_group->IsSupported(qnn_model_wrapper, logger_);
    const bool supported = support_status.IsOK();

    LogNodeSupport(logger_, *qnn_node_group, support_status);
    if (supported) {
      for (const OrtNodeUnit* node_unit : qnn_node_group->GetNodeUnits()) {
        for (const OrtNode* node : node_unit->GetAllNodesInGroup()) {
          supported_nodes.push_back(node);
        }
      }
    } else if (options_.enable_framework_op_trace) {
      std::vector<qnn::UnsupportedNodeInfo> batch;
      for (const OrtNodeUnit* node_unit : qnn_node_group->GetNodeUnits()) {
        for (const OrtNode* node : node_unit->GetAllNodesInGroup()) {
          Ort::ConstNode const_node(node);
          batch.push_back({
              std::string(const_node.GetName()),
              std::string(const_node.GetOperatorType()),
              const_node.GetId(),
              std::string(support_status.GetErrorMessage()),
          });
        }
      }
      if (!batch.empty()) {
        unsupported_nodes.insert(unsupported_nodes.end(),
                                 std::make_move_iterator(batch.begin()),
                                 std::make_move_iterator(batch.end()));
      }
    }
  }
  return nullptr;
}

OrtStatus* QnnEp::GetMultiSocSupportedNodes(const OrtGraph* graph,
                                            const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_unit_map,
                                            const size_t node_unit_size,
                                            std::vector<const OrtNode*>& supported_nodes,
                                            std::vector<qnn::UnsupportedNodeInfo>& unsupported_nodes) const {
  // Collect each SoC's rejections tagged with its SoC label, then merge into one
  // row per ONNX node via MergePerSocUnsupportedNodes.
  std::vector<qnn::PerSocUnsupportedNodes> per_soc_unsupported;
  if (options_.enable_framework_op_trace) {
    per_soc_unsupported.reserve(options_.htp_arch_per_soc.size());
  }

  // Iterate each SoC and intersect supported nodes.
  for (size_t idx = 0; idx < options_.htp_arch_per_soc.size(); ++idx) {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Getting supported nodes for HTP arch " + std::to_string(options_.htp_arch_per_soc[idx]) +
                 " and SoC model " + std::to_string(options_.soc_model_per_soc[idx]) + ".")
                    .c_str());

    // Complete setup for device and context.
    ScopedPerSocQnnBackendSetup scoped_backend_setup(*this);
    RETURN_IF_NOT_OK(scoped_backend_setup.Init(idx));

    // Get SoC-specific supported and unsupported nodes.
    std::vector<const OrtNode*> supported_nodes_per_soc;
    std::vector<qnn::UnsupportedNodeInfo> unsupported_nodes_per_soc;
    RETURN_IF_NOT_NULL(GetSupportedNodes(graph,
                                         node_unit_map,
                                         node_unit_size,
                                         supported_nodes_per_soc,
                                         unsupported_nodes_per_soc));

    // Tag this SoC's rejections with its (htp_arch, soc_model) label for merging.
    // Identical (arch, soc_model) configs share a label and merge — acceptable,
    // they are indistinguishable targets.
    if (options_.enable_framework_op_trace) {
      per_soc_unsupported.emplace_back(options_.htp_arch_per_soc[idx], options_.soc_model_per_soc[idx],
                                       std::move(unsupported_nodes_per_soc));
    }

    if (idx == 0) {
      // Directly move for the first SoC.
      supported_nodes = std::move(supported_nodes_per_soc);
    } else {
      // Incrementally remove nodes not supported in later SoC from the list.
      std::unordered_set<size_t> supported_node_ids_per_soc;
      supported_node_ids_per_soc.reserve(supported_nodes_per_soc.size());
      for (const OrtNode* node : supported_nodes_per_soc) {
        supported_node_ids_per_soc.insert(Ort::ConstNode(node).GetId());
      }

      auto not_contains = [&supported_node_ids_per_soc](const OrtNode* node) {
        return supported_node_ids_per_soc.find(Ort::ConstNode(node).GetId()) == supported_node_ids_per_soc.end();
      };
      supported_nodes.erase(std::remove_if(supported_nodes.begin(), supported_nodes.end(), not_contains),
                            supported_nodes.end());
    }
  }

  if (options_.enable_framework_op_trace) {
    std::vector<qnn::UnsupportedNodeInfo> merged = qnn::MergePerSocUnsupportedNodes(per_soc_unsupported);
    unsupported_nodes.insert(unsupported_nodes.end(),
                             std::make_move_iterator(merged.begin()),
                             std::make_move_iterator(merged.end()));
  }

  return nullptr;
}

static bool EpSharedContextsHasAllGraphs(const OrtGraph* graph, const OrtApi& ort_api, const Ort::Logger& logger) {
  size_t num_nodes = 0;
  if (ort_api.Graph_GetNumNodes(graph, &num_nodes) != nullptr) {
    return false;
  }

  std::vector<const OrtNode*> graph_nodes(num_nodes);
  if (ort_api.Graph_GetNodes(graph, graph_nodes.data(), graph_nodes.size()) != nullptr) {
    return false;
  }

  for (const OrtNode* node : graph_nodes) {
    const char* op_type = nullptr;
    if (ort_api.Node_GetOperatorType(node, &op_type) != nullptr) {
      return false;
    }

    OrtNodeAttrHelper node_helper(*node);
    std::string cache_source = qnn::utils::GetLowercaseString(node_helper.Get(qnn::SOURCE, ""));

    if (op_type == qnn::EPCONTEXT_OP && (cache_source == "qnnexecutionprovider" || cache_source == "qnn")) {
      const char* node_name = nullptr;
      if (ort_api.Node_GetName(node, &node_name) != nullptr) {
        return false;
      }

      if (!SharedContext::GetInstance().HasQnnModel(node_name)) {
        ORT_CXX_LOG(logger,
                    ORT_LOGGING_LEVEL_VERBOSE,
                    ("Graph: " +
                     std::string(node_name) +
                     " from EpContext node not found from shared EP contexts.")
                        .c_str());
        return false;
      }
    }
  }

  return true;
}

static void GetMainEPCtxNodes(const OrtGraph* graph,
                              const OrtApi& ort_api,
                              std::unordered_set<const OrtNode*>& ep_context_nodes,
                              const Ort::Logger& logger) {
  size_t num_nodes = 0;
  if (ort_api.Graph_GetNumNodes(graph, &num_nodes) != nullptr) {
    return;
  }

  std::vector<const OrtNode*> graph_nodes(num_nodes);
  if (ort_api.Graph_GetNodes(graph, graph_nodes.data(), graph_nodes.size()) != nullptr) {
    return;
  }

  for (size_t node_idx = 0; node_idx < num_nodes; ++node_idx) {
    const OrtNode* node = graph_nodes[node_idx];

    const char* op_type = nullptr;
    if (ort_api.Node_GetOperatorType(node, &op_type) != nullptr) {
      continue;
    }

    OrtNodeAttrHelper node_helper(*node);
    bool is_main_context = node_helper.Get(qnn::MAIN_CONTEXT, static_cast<int64_t>(0));
    std::string cache_source = qnn::utils::GetLowercaseString(node_helper.Get(qnn::SOURCE, ""));

    if (is_main_context &&
        op_type == qnn::EPCONTEXT_OP &&
        (cache_source == "qnnexecutionprovider" || cache_source == "qnn")) {
      const char* node_name = nullptr;
      auto node_status = ort_api.Node_GetName(node, &node_name);
      if (node_status != nullptr) {
        ort_api.ReleaseStatus(node_status);
        continue;
      }
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  ("EPContext Node found: [1] index: [" +
                   std::to_string(node_idx) +
                   "] name: [" +
                   std::string(node_name) +
                   "]")
                      .c_str());

      ep_context_nodes.insert(node);
    }
  }
}

void QnnEp::PartitionCtxModel(const OrtGraph* graph, OrtEpGraphSupportInfo* graph_support_info) {
  // Get all nodes from the graph
  size_t num_nodes = 0;
  if (ort_api.Graph_GetNumNodes(graph, &num_nodes) != nullptr) {
    return;
  }

  std::vector<const OrtNode*> graph_nodes(num_nodes);
  if (ort_api.Graph_GetNodes(graph, graph_nodes.data(), graph_nodes.size()) != nullptr) {
    return;
  }

  std::vector<std::vector<const OrtNode*>> supported_groups;
  size_t num_supported_groups = 0;

  for (size_t node_idx = 0; node_idx < num_nodes; ++node_idx) {
    const OrtNode* node = graph_nodes[node_idx];

    const char* op_type = nullptr;
    if (ort_api.Node_GetOperatorType(node, &op_type) != nullptr) {
      continue;
    }

    OrtNodeAttrHelper node_helper(*node);
    std::string cache_source = qnn::utils::GetLowercaseString(node_helper.Get(qnn::SOURCE, ""));

    if (op_type == qnn::EPCONTEXT_OP && (cache_source == "qnnexecutionprovider" || cache_source == "qnn")) {
      const char* node_name = nullptr;
      auto partition_status = ort_api.Node_GetName(node, &node_name);
      if (partition_status != nullptr) {
        ort_api.ReleaseStatus(partition_status);
        continue;
      }

      std::string log_message = "Node supported: [1] index: [" + std::to_string(node_idx) +
                                "] name: [" + (node_name ? node_name : std::string("unknown")) +
                                "] Operator type: [EPContext] index: [" + std::to_string(node_idx) + "]";
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_VERBOSE, log_message.c_str());

      std::vector<const OrtNode*> supported_group{node};
      OrtNodeFusionOptions node_fusion_options = {};
      node_fusion_options.ort_version_supported = ORT_API_VERSION;

      auto add_status = ep_api.EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                                                                 supported_group.data(),
                                                                 supported_group.size(),
                                                                 &node_fusion_options);
      if (add_status != nullptr) {
        ort_api.ReleaseStatus(add_status);
        continue;
      }

      ++num_supported_groups;
    }
  }

  std::string summary_msg = "Number of partitions supported by QNN EP: " + std::to_string(num_supported_groups) +
                            ", number of nodes in the graph: " + std::to_string(num_nodes) +
                            ", number of nodes supported by QNN: " + std::to_string(num_supported_groups);
  ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO, summary_msg.c_str());
}

static void GetContextOnnxModelFilePath(const std::string& user_context_cache_path,
                                        const std::basic_string<ORTCHAR_T>& model_path_string,
                                        std::basic_string<ORTCHAR_T>& context_model_path) {
  // always try the path set by user first, it's the only way to set it if load model from memory
  if (!user_context_cache_path.empty()) {
    context_model_path = FILEPATH_TO_STRING(std::filesystem::path(user_context_cache_path));
  } else if (!model_path_string.empty()) {  // model loaded from file
    context_model_path = model_path_string;
  }
}

OrtStatus* ORT_API_CALL QnnEp::GetGenieCapability(OrtEp* this_ptr,
                                                  const OrtGraph* graph,
                                                  OrtEpGraphSupportInfo* graph_support_info) {
  // CREATE GENIE_BACKEND_MANAGER
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);
  if (!ep->genie_backend_manager_) {
    ep->genie_backend_manager_ = qnn::GenieBackendManager::Create(
        qnn::GenieBackendManagerConfig{kDefaultGenieBackendPath}, ep->logger_);
    auto setup_st = ep->genie_backend_manager_->SetupBackend();
    if (!setup_st.IsOK()) {
      return ep->ort_api.CreateStatus(ORT_EP_FAIL, setup_st.GetErrorMessage().c_str());
    }
  }
  ep->genie_api_loader_ = std::make_shared<GenieApiLoader>((ep->genie_backend_manager_)->GetGenieBackendHandle());
  // Get all nodes from the graph
  size_t num_nodes = 0;
  if (ep->ort_api.Graph_GetNumNodes(graph, &num_nodes) != nullptr) {
    return ep->ort_api.CreateStatus(ORT_EP_FAIL, "Graph_GetNumNodes failed");
  }
  if (num_nodes != 1) {
    return ep->ort_api.CreateStatus(ORT_EP_FAIL, "Number of nodes must be 1 for Genie");
  }
  std::vector<const OrtNode*> graph_nodes(num_nodes);
  if (ep->ort_api.Graph_GetNodes(graph, graph_nodes.data(), graph_nodes.size()) != nullptr) {
    return ep->ort_api.CreateStatus(ORT_EP_FAIL, "Graph Creation error");
  }

  // Identify the single node in the graph (which should be the only node)
  const OrtNode* node = graph_nodes[0];
  std::vector<const OrtNode*> supported_group{node};
  OrtNodeFusionOptions node_fusion_options = {};
  node_fusion_options.ort_version_supported = ORT_API_VERSION;
  auto add_status = ep->ep_api.EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                                                                 supported_group.data(),
                                                                 supported_group.size(),
                                                                 &node_fusion_options);
  if (add_status != nullptr) {
    return ep->ort_api.CreateStatus(ORT_EP_FAIL, "Error adding Node.");
  }
  return nullptr;
}

OrtStatus* ORT_API_CALL QnnEp::GetCapabilityImpl(OrtEp* this_ptr,
                                                 const OrtGraph* graph,
                                                 OrtEpGraphSupportInfo* graph_support_info) noexcept {
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);

  // Best-effort diagnostic dump of the ONNX graph the EP just received.
  // Fires before any subgraph / EPContext / Genie / backend-setup early
  // return below so every GetCapability invocation produces a dump file —
  // including subgraphs and sessions that later fail to set up a backend
  // (precisely the cases where a "what did the EP see?" artifact is most
  // useful). Filename is sanitized graph name + per-EP counter; the
  // matcher's recommended consumption is "highest counter per unique
  // sanitized name" (see docs/execution_providers/QNN-ExecutionProvider.md).
  if (ep->options_.dump_qnn_ep_input_graph) {
    Ort::ConstGraph dump_graph{graph};
    // SanitizeGraphNameForFilename returns "graph" when the input is empty
    // or sanitizes to empty, so a single call covers both the present-name
    // and missing-name paths.
    std::string graph_name = qnn::SanitizeGraphNameForFilename(std::string(dump_graph.GetName()));
    size_t count = ep->dump_qnn_ep_input_graph_count_++;
    std::filesystem::path out_path =
        std::filesystem::path(ep->options_.dump_qnn_ep_input_graph_dir) /
        (graph_name + "." + std::to_string(count) + "_qnn_ep_input_graph.json");
    // Best-effort diagnostic: failures are already logged inside the dumper,
    // so the bool return is intentionally discarded.
    qnn::DumpQnnEpInputGraphToJson(graph, out_path, ep->logger_);
  }

  const OrtNode* parent_node = nullptr;
  RETURN_IF_NOT_NULL(ep->ort_api.Graph_GetParentNode(graph, &parent_node));
  if (parent_node != nullptr) {
    return nullptr;
  }

  size_t num_nodes_in_graph = 0;
  RETURN_IF_NOT_NULL(ep->ort_api.Graph_GetNumNodes(graph, &num_nodes_in_graph));
  if (num_nodes_in_graph == 0) {
    return nullptr;
  }

  ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_VERBOSE,
              ep->is_post_layout_transform_
                  ? "GetCapability pass 2 (post-Layout-Transform; post-LT-gated fusions enabled)"
                  : "GetCapability pass 1 (pre-Layout-Transform; post-LT-gated fusions dormant)");
  auto post_lt_marker = gsl::finally([ep] { ep->is_post_layout_transform_ = true; });

#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    return ep->GetQairtCapability(graph, graph_support_info, num_nodes_in_graph);
  }
#endif

  // Genie Pathway
  if (qnn::GraphHasDlcContextNode(graph, ep->ort_api)) {
#if defined(_WIN32) && QNN_ARCH_ARM64
    return ep->GetGenieCapability(this_ptr, graph, graph_support_info);
#else
    return ep->ort_api.CreateStatus(ORT_EP_FAIL,
                                    "Genie execution pathway is unsupported on this platform.");
#endif
  }

  bool is_qnn_ctx_model = qnn::GraphHasEpContextNode(graph, ep->ort_api);

  // Compatibility validation precedes GetCapability and therefore cannot
  // inspect the graph to determine is_qnn_ctx_model. It tentatively prepares
  // a cached-context backend so a real EPContext can reuse it. If this graph
  // is not an EPContext model, discard that tentative setup and let the
  // regular setup below create the backend with the actual graph's settings.
  if (!is_qnn_ctx_model && ep->backend_setup_from_compatibility_check_) {
    ep->backend_setup_from_compatibility_check_ = false;
    ep->qnn_backend_manager_->ReleaseResources();
  }

  if (is_qnn_ctx_model && ep->options_.share_ep_contexts && SharedContext::GetInstance().HasSharedQnnModels()) {
    if (EpSharedContextsHasAllGraphs(graph, ep->ort_api, ep->logger_)) {
      ep->PartitionCtxModel(graph, graph_support_info);
      return nullptr;
    }
  }

  std::unordered_map<std::string, std::unique_ptr<std::vector<std::string>>> context_bin_map;
  if (ep->options_.htp_share_resource_optimization) {
    std::unordered_set<const OrtNode*> ep_ctx_nodes;
    GetMainEPCtxNodes(graph, ep->ort_api, ep_ctx_nodes, ep->logger_);

    std::basic_string<ORTCHAR_T> model_path = GetModelPathString(graph, ep->ort_api);
    std::basic_string<ORTCHAR_T> context_model_path;
    GetContextOnnxModelFilePath(ep->options_.context_cache_path, model_path, context_model_path);

    std::filesystem::path parent_path = std::filesystem::path(context_model_path).parent_path();

    for (auto& ep_ctx_node : ep_ctx_nodes) {
      // Get the ep_cache_context attribute from the node
      const OrtOpAttr* ep_cache_context_attr = nullptr;
      if (ep->ort_api.Node_GetAttributeByName(ep_ctx_node, "ep_cache_context", &ep_cache_context_attr) == nullptr && ep_cache_context_attr != nullptr) {
        char context_buffer[512] = {0};
        size_t context_len = 0;
        if (ep->ort_api.ReadOpAttr(ep_cache_context_attr, ORT_OP_ATTR_STRING, context_buffer, sizeof(context_buffer) - 1, &context_len) == nullptr) {
          std::filesystem::path resolved_context_path;
          RETURN_IF_NOT_OK(qnn::ResolveEpContextBinaryPath(parent_path,
                                                           std::string(context_buffer, context_len),
                                                           resolved_context_path));
          const std::string context_bin_filepath = resolved_context_path.string();

          if (context_bin_map.find(context_bin_filepath) == context_bin_map.end()) {
            context_bin_map.emplace(context_bin_filepath, std::make_unique<std::vector<std::string>>());
            // Push context bin filepath for lookup between sessions
            context_bin_map.at(context_bin_filepath)->push_back(context_bin_filepath);
          }

          // Add the node name to the context bin map
          const char* node_name = nullptr;
          if (ep->ort_api.Node_GetName(ep_ctx_node, &node_name) == nullptr && node_name != nullptr) {
            context_bin_map.at(context_bin_filepath)->push_back(std::string(node_name));
          }
        }
      }
    }
  }

  Ort::Status rt;
  if (!ep->options_.enable_multi_soc_ep_context) {
    rt = ep->qnn_backend_manager_->SetupBackend(is_qnn_ctx_model,
                                                ep->options_.context_cache_enabled || ep->options_.prepare_and_load,
                                                ep->options_.share_ep_contexts,
                                                ep->options_.htp_share_resource_optimization,
                                                ep->options_.enable_file_mapped_weights,
                                                ep->rpcmem_library_,
                                                context_bin_map,
                                                *ep->io_dispatch_,
                                                ep->options_.enable_htp_extended_udma_mode,
                                                ep->options_.prepare_only,
                                                ep->options_.enable_htp_graph_splitting,
                                                ep->options_.htp_graph_splitting_num_prepare_threads);
  } else {
    rt = ep->qnn_backend_manager_->SetupBackendExceptDeviceAndContext();
    if (rt.IsOK() && ep->options_.share_ep_contexts) {
      // In multi-SoC weight sharing usage, setup now with all devices and contexts created for target SoCs.
      // These devices and contexts are shared with later sessions, where following models will be compiled into.
      rt = ep->qnn_backend_manager_->SetupDevicesAndContexts(ep->options_.htp_arch_per_soc,
                                                             ep->options_.soc_model_per_soc,
                                                             ep->options_.share_ep_contexts,
                                                             ep->options_.enable_htp_extended_udma_mode,
                                                             ep->options_.prepare_only,
                                                             ep->enable_htp_ref_weight_sharing_,
                                                             ep->options_.enable_htp_graph_splitting,
                                                             ep->options_.htp_graph_splitting_num_prepare_threads);
    }
  }

  context_bin_map.clear();

  if (!rt.IsOK()) {
    const std::string message = "QNN SetupBackend failed " + rt.GetErrorMessage();
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_ERROR, message.c_str());
    return ep->ort_api.CreateStatus(ORT_EP_FAIL, message.c_str());
  }

  RETURN_IF_NOT_NULL(ep->ValidateCapabilityPreconditions(is_qnn_ctx_model));

  if (qnn::IsNpuBackend(ep->qnn_backend_manager_->GetQnnBackendType()) &&
      (!ep->options_.enable_multi_soc_ep_context || ep->options_.share_ep_contexts)) {
    // Create the HTP power config id (and its release timer) for the main thread.
    // The perf mode itself is not voted here: it is applied around graph compile
    // via the INIT_START/INIT_DONE power guard in CompileImpl, and per run via
    // SetPerThreadHtpPowerConfigs. The id is torn down with the session, so a
    // session created but never run ends compile in the relaxed state and frees
    // its vote on destruction.
    ep->CreateHtpPowerConfigId();

    ep->WarnIfHnrdPathActive();
  }

  if (is_qnn_ctx_model) {
    ep->PartitionCtxModel(graph, graph_support_info);
    return nullptr;
  }

  return ep->GetOnnxGraphCapability(graph, graph_support_info, num_nodes_in_graph, is_qnn_ctx_model);
}

OrtStatus* QnnEp::ValidateCapabilityPreconditions(bool is_qnn_ctx_model) {
  // op_affinity: the GQA builder may trigger the known performance regression on HTP,
  // so HTP sessions default to keeping GQA on CPU
  // -- users can opt into HTP via the op_affinity config once they've validated it.
  const qnn::QnnBackendType resolved_backend = GetSelectedBackendType();
  if (resolved_backend == qnn::QnnBackendType::HTP) {
    options_.model_settings.op_affinity.SeedDefaultIfAbsent("GroupQueryAttention", qnn::QnnBackendType::CPU);
  }

  const auto rt = options_.model_settings.op_affinity.ValidateForSessionBackend(resolved_backend);

  if (!rt.IsOK()) {
    const std::string message = "Op Affinity validation failed: " + rt.GetErrorMessage();
    ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_ERROR, message.c_str());
    return ort_api.CreateStatus(ORT_EP_FAIL, message.c_str());
  }

  // Report error if QNN CPU backend is loaded while CPU fallback is disabled
  if (options_.disable_cpu_ep_fallback && GetSelectedBackendType() == qnn::QnnBackendType::CPU) {
    return ort_api.CreateStatus(ORT_EP_FAIL, "Qnn CPU backend is loaded while CPU fallback is disabled.");
  }

  if ((options_.context_cache_enabled || is_qnn_ctx_model) && !qnn::IsQpuBackend(GetSelectedBackendType())) {
    return ort_api.CreateStatus(ORT_EP_FAIL, "Qnn context cache only works for HTP/DSP/GPU backend.");
  }

  return nullptr;
}

OrtStatus* QnnEp::GetOnnxGraphCapability(const OrtGraph* graph, OrtEpGraphSupportInfo* graph_support_info,
                                         size_t num_nodes_in_graph, bool is_qnn_ctx_model) {
  auto* ep = this;
  // Reset the flag in case there are patterns rejected in the first GetCapability pass but supported in the second.
  if (ep->is_post_layout_transform_) {
    ep->has_unsupported_nodes_wo_cpu_fallback_ = false;
  }

  // GetCapability runs up to twice. Clear before pass 2 so its collection
  // supersedes pass 1; pass 1's data is kept for the all-unsupported flush below
  // (reached only on pass 1, since pass 2 doesn't run when nothing is supported).
  if (ep->options_.enable_framework_op_trace && ep->is_post_layout_transform_) {
    ep->op_trace_builder_.Reset();
  }

  // Store original graph I/O order for use in Compile.
  // The partitioning process may reorder inputs, so we capture the original order here.
  {
    Ort::ConstGraph ort_graph{graph};

    std::vector<std::string> input_order;
    std::vector<qnn::UnconsumedGraphInput> unconsumed_inputs;
    for (const auto& input : ort_graph.GetInputs()) {
      // Skip initializers - only track true model inputs
      if (!input.IsConstantInitializer()) {
        input_order.push_back(input.GetName());

        if (input.GetConsumers().empty() && !input.IsGraphOutput()) {
          auto type_info = input.TypeInfo();
          bool representable = false;
          std::vector<int64_t> shape;
          ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
          if (type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
            auto shape_info = type_info.GetTensorTypeAndShapeInfo();
            elem_type = shape_info.GetElementType();
            shape = shape_info.GetShape();
            Qnn_DataType_t qnn_data_type = QNN_DATATYPE_UNDEFINED;
            representable = std::all_of(shape.begin(), shape.end(), [](int64_t d) { return d >= 0; }) &&
                            qnn::utils::OnnxDataTypeToQnnDataType(elem_type, qnn_data_type, /*is_quantized=*/false,
                                                                  ep->GetSelectedBackendType());
          }
          if (representable) {
            unconsumed_inputs.push_back({input.GetName(), elem_type, std::move(shape)});
          } else {
            ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_WARNING,
                        ("Unconsumed graph input '" + input.GetName() +
                         "' has a dynamic shape or unsupported type and is omitted from the serialized signature.")
                            .c_str());
          }
        }
      }
    }

    std::vector<std::string> output_order;
    for (const auto& output : ort_graph.GetOutputs()) {
      output_order.push_back(output.GetName());
    }

    if (!ep->onnx_graph_io_.has_value()) {
      ep->onnx_graph_io_.emplace(qnn::OnnxGraphIo{std::move(input_order), std::move(output_order),
                                                  std::move(unconsumed_inputs)});
    }
  }

  // Get node units for the ABI layer
  std::vector<std::unique_ptr<OrtNodeUnit>> node_unit_holder;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map;

  std::tie(node_unit_holder, node_unit_map) = GetAllOrtNodeUnits(ep->ort_api, graph, ep->logger_);

  // Analyze nodes for QNN support
  std::vector<const OrtNode*> supported_nodes;
  if (!ep->options_.enable_multi_soc_ep_context) {
    RETURN_IF_NOT_NULL(ep->GetSupportedNodes(graph,
                                             node_unit_map,
                                             node_unit_holder.size(),
                                             supported_nodes,
                                             ep->op_trace_builder_.UnsupportedNodes()));
  } else {
    RETURN_IF_NOT_NULL(ep->GetMultiSocSupportedNodes(graph,
                                                     node_unit_map,
                                                     node_unit_holder.size(),
                                                     supported_nodes,
                                                     ep->op_trace_builder_.UnsupportedNodes()));
  }

  // Helper function that returns a string that lists all unsupported nodes.
  // Ex: { name: mul_123, type: Mul }, {}, ...
  auto get_unsupported_node_names = [&node_unit_holder, &supported_nodes]() -> std::string {
    std::stringstream ss;
    const size_t num_node_units = node_unit_holder.size();

    for (size_t i = 0; i < num_node_units; ++i) {
      const auto& node_unit = node_unit_holder[i];

      auto it = std::find(supported_nodes.begin(), supported_nodes.end(), &node_unit->GetNode());
      if (it == supported_nodes.end()) {
        ss << "{ name: " << node_unit->Name() << ", type: " << node_unit->OpType() << " }";
        if (i == num_node_units - 1) {
          ss << ", ";
        }
      }
    }

    return ss.str();
  };

  // If no supported nodes, return empty
  if (supported_nodes.empty()) {
    // ORT does not invoke CompileImpl when no nodes are supported, so the
    // unsupported list collected in GetSupportedNodes would otherwise be
    // discarded. Flush a trace here so the diagnostic record (why every node
    // was rejected) is preserved.
    if (ep->options_.enable_framework_op_trace && !ep->op_trace_builder_.UnsupportedNodes().empty()) {
      // CompileImpl is skipped here, so record every configured SoC (multi-SoC)
      // or the live target (single-SoC) before writing.
      if (ep->options_.enable_multi_soc_ep_context) {
        ep->AppendMultiSocTraces();
      } else {
        ep->AppendSingleSocTrace();
      }
      ep->WriteFrameworkOpTrace(graph);
    }

    // This flag will in fact have no effect as QnnEp::Compile will be entirely skipped without any supported nodes.
    // Considering the bottleneck for large models should be in graph finalize instead of ORT Core graph
    // transformations and the cases of completely no supported nodes should be rather rare, it may be okay not to stop
    // session initialization immediately like partial support cases like below.
    // Setting to true here is merely to make the flag consistent.
    if (!is_qnn_ctx_model && ep->options_.disable_cpu_ep_fallback) {
      ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_ERROR, "No nodes are supported in QNN EP.");
      ep->has_unsupported_nodes_wo_cpu_fallback_ = true;
    }

    return nullptr;
  }

  size_t num_of_supported_nodes = 0;
  std::vector<std::vector<const OrtNode*>> partitions = utils::CreateSupportedPartitionNodeGroups(graph,
                                                                                                  ep->ort_api,
                                                                                                  supported_nodes,
                                                                                                  ep->name_,
                                                                                                  node_unit_map);

  // Filter out partitions that consist of a single QuantizeLinear or DequantizeLinear node.
  // We also count the number of supported nodes in all valid partitions.
  for (const std::vector<const OrtNode*>& partition : partitions) {
    size_t nodes_in_partition = partition.size();
    if (nodes_in_partition == 1 && !is_qnn_ctx_model) {
      const char* op_type = nullptr;
      auto partition_op_status = ep->ort_api.Node_GetOperatorType(partition[0], &op_type);
      if (partition_op_status != nullptr) {
        ep->ort_api.ReleaseStatus(partition_op_status);
        continue;
      }
      if (std::string(op_type) == "QuantizeLinear" || std::string(op_type) == "DequantizeLinear") {
        ORT_CXX_LOG(ep->logger_,
                    ORT_LOGGING_LEVEL_WARNING,
                    "QNN EP does not support a single Quantize/Dequantize node in a partition.");
        continue;
      }
    }

    OrtNodeFusionOptions node_fusion_options = {};
    node_fusion_options.ort_version_supported = ORT_API_VERSION;
    RETURN_IF_NOT_NULL(ep->ep_api.EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                                                                    partition.data(),
                                                                    partition.size(),
                                                                    &node_fusion_options));

    num_of_supported_nodes += nodes_in_partition;
  }

  // Print list of unsupported nodes to the ERROR logger if the CPU EP
  // has been disabled for this inference session.
  if (!is_qnn_ctx_model && ep->options_.disable_cpu_ep_fallback && num_nodes_in_graph != num_of_supported_nodes) {
    ORT_CXX_LOG(ep->logger_,
                ORT_LOGGING_LEVEL_ERROR,
                ("Unsupported nodes in QNN EP: " + get_unsupported_node_names()).c_str());
    ep->has_unsupported_nodes_wo_cpu_fallback_ = true;
  }

  return nullptr;
}

OrtStatus* QnnEp::CompileOnnxModel(const OrtGraph** graphs,
                                   const OrtNode** fused_nodes,
                                   size_t count,
                                   OrtNodeComputeInfo** node_compute_infos,
                                   const qnn::HtpGraphConfigs_t& htp_graph_configs,
                                   bool collect_subgraph_traces) {
#if defined(_WIN32) && QNN_ARCH_ARM64
  // Initialize now for possible reuse in loop
  auto finalize_start = std::chrono::steady_clock::time_point::min();
  auto end = std::chrono::steady_clock::time_point::min();
  std::chrono::milliseconds total_finalize_time{0};

  auto compile_start = std::chrono::steady_clock::now();
  std::vector<GraphFinalizationInfo_t> model_infos;

  bool use_multithreaded_prepare = count >= 5 || options_.num_graph_prepare_threads > 1;
  if (use_multithreaded_prepare) {
    model_infos.reserve(count);
  } else {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Only using single thread for graph prepare due to graph count (" + std::to_string(count) + ") or user request.").c_str());
  }
#endif

  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    const OrtGraph* graph = graphs[graph_idx];
    const OrtNode* fused_node = fused_nodes[graph_idx];
    const std::string fused_node_name = Ort::ConstNode(fused_node).GetName();

    std::unique_ptr<qnn::QnnModel> qnn_model = std::make_unique<qnn::QnnModel>(
        qnn_backend_manager_.get(), static_cast<const ApiPtrs&>(*this));

    qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> htp_graph_configs_builder(
        QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
    qnn::PopulateHtpGraphConfigs(qnn_backend_manager_->GetQnnBackendType(), htp_graph_configs, htp_graph_configs_builder);

    std::vector<const QnnGraph_Config_t*> all_graph_configs;
    const QnnGraph_Config_t** htp_configs = htp_graph_configs_builder.GetQnnConfigs();
    if (htp_configs) {
      // Reserve enough for configs + nullptr
      all_graph_configs.reserve(htp_graph_configs_builder.GetSize() + 1);
      for (const QnnGraph_Config_t** config = htp_configs; *config; ++config) {
        all_graph_configs.push_back(*config);
      }
    }

    qnn::QnnSerializerConfig* qnn_serializer_config = qnn_backend_manager_->GetQnnSerializerConfig();
    if (qnn_serializer_config) {
      // We don't bother reserving here to keep the API simpler. Also note that if we're here,
      // we're likely debugging and not waiting for inference.
      qnn_serializer_config->SetGraphName(fused_node_name);
      const QnnGraph_Config_t** serializer_configs = qnn_serializer_config->Configure();
      if (serializer_configs) {
        for (const QnnGraph_Config_t** config = serializer_configs; *config; ++config) {
          all_graph_configs.push_back(*config);
        }
      }
    }

    const QnnGraph_Config_t** all_graph_configs_ptr = nullptr;
    if (!all_graph_configs.empty()) {
      all_graph_configs.push_back(nullptr);
      all_graph_configs_ptr = all_graph_configs.data();
    }

    // Get original input/output order captured in GetCapability
    if (!onnx_graph_io_.has_value()) {
      return ort_api.CreateStatus(ORT_EP_FAIL,
                                  "ONNX I/O names not found. GetCapability must be called before Compile.");
    }
    const auto& onnx_input_names = onnx_graph_io_->inputs;
    const auto& onnx_output_names = onnx_graph_io_->outputs;

    // Build context for graph composition
    qnn::QnnModelContext context{
        /*ort_graph=*/*graph,
        /*fused_node=*/*fused_node,
        /*logger=*/logger_,
        /*onnx_input_names=*/&onnx_input_names,
        /*onnx_output_names=*/&onnx_output_names,
        /*model_settings=*/&options_.model_settings,
        /*graph_configs=*/all_graph_configs_ptr,
        /*tensor_name_overrides=*/&tensor_name_overrides_,
        /*json_qnn_graph_path=*/std::string{}};

    // They belong to no partition, so only a single-partition serialized graph can carry them.
    if (qnn_serializer_config != nullptr && count == 1) {
      context.unconsumed_inputs = &onnx_graph_io_->unconsumed_inputs;
    }

    // subgraph_traces are SoC-agnostic, so the FCB multi-SoC loop collects them
    // only on its first iteration (collect_subgraph_traces=false thereafter).
    if (options_.enable_framework_op_trace && collect_subgraph_traces) {
      context.op_trace_output = op_trace_builder_.NewSubgraphSlot();
    }

    if (options_.dump_json_qnn_graph) {
      namespace fs = std::filesystem;
      context.json_qnn_graph_path =
          (fs::path(options_.json_qnn_graph_dir) / fs::path(fused_node_name + ".json")).string();
    }

    RETURN_IF_NOT_OK(qnn_model->ComposeGraph(context));
    if (qnn_backend_manager_->GetQnnBackendType() == qnn::QnnBackendType::HTP &&
        htp_graph_configs.enable_htp_predication) {
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_VERBOSE, "HTP graph predication enabled during preparation.");
    }
#if defined(_WIN32) && QNN_ARCH_ARM64
    if (use_multithreaded_prepare) {
      auto& model_info = model_infos.emplace_back();
      model_info.model_name = fused_node_name;
      model_info.model = std::move(qnn_model);
      model_info.graph_idx = graph_idx;
    } else {
      finalize_start = std::chrono::steady_clock::now();
#endif
      {
        // Boost the HTP only around graphFinalize() -- the accelerator-side graph
        // compilation. ComposeGraph above is host-side (graphAddNode), so the HTP is
        // deliberately left relaxed during it. The perf config id is valid here in both
        // the single-SoC path (created at GetCapability) and the multi-SoC path (created
        // per-SoC by ScopedPerSocQnnBackendSetup::Init before CompileOnnxModel runs).
        uint32_t htp_power_config_id = 0;
        bool valid_power_config_id = GetHtpPowerConfigId(htp_power_config_id);
        qnn::power::HtpPerfConfig_t perf_config{htp_power_config_id, options_.htp_performance_mode,
                                                options_.rpc_polling_time, options_.rpc_control_latency};
        qnn::HtpPowerStateGuard power_guard(
            &qnn_backend_manager_->GetHtpPowerConfigManager(),
            valid_power_config_id,
            qnn::power::GraphState::INIT_START, qnn::power::GraphState::INIT_DONE,
            perf_config,
            logger_);
        RETURN_IF_NOT_OK(power_guard.SetPreRunHtpPerfStatus());
        RETURN_IF_NOT_OK(qnn_model->FinalizeGraphs(logger_));
        RETURN_IF_NOT_OK(power_guard.SetPostRunHtpPerf());
      }
#if defined(_WIN32) && QNN_ARCH_ARM64
      end = std::chrono::steady_clock::now();
      total_finalize_time += std::chrono::duration_cast<std::chrono::milliseconds>(end - finalize_start);
#endif

      // SetupQnnInputOutput populates qnn_input_infos_/qnn_output_infos_ which are only consumed
      // in ExecuteGraph during inference. In prepare_only/prepare_and_load mode these compile-time
      // models are discarded after binary extraction, so skip.
      if (!options_.prepare_only && !options_.prepare_and_load) {
        RETURN_IF_NOT_OK(qnn_model->SetupQnnInputOutput(logger_));
      }

      qnn_models_.emplace(fused_node_name, std::move(qnn_model));

      auto node_compute_info = std::make_unique<QnnNodeComputeInfo>(*this);
      node_compute_infos[graph_idx] = node_compute_info.release();
#if defined(_WIN32) && QNN_ARCH_ARM64
    }
#endif
  }

#if defined(_WIN32) && QNN_ARCH_ARM64
  if (use_multithreaded_prepare) {
    qnn::thread::QnnJobThreadPool tp(options_.num_graph_prepare_threads);
    tp.Start();
    finalize_start = std::chrono::steady_clock::now();

    // Boost the HTP once around the whole finalize batch. graphFinalize() is the
    // accelerator-side work; the preceding ComposeGraph loop is host-side and runs
    // relaxed. The boost is a single global vote on the perf config id, so one guard
    // for the batch is correct -- do not vote from inside the per-thread jobs.
    uint32_t htp_power_config_id = 0;
    bool valid_power_config_id = GetHtpPowerConfigId(htp_power_config_id);
    qnn::power::HtpPerfConfig_t perf_config{htp_power_config_id, options_.htp_performance_mode,
                                            options_.rpc_polling_time, options_.rpc_control_latency};
    qnn::HtpPowerStateGuard power_guard(
        &qnn_backend_manager_->GetHtpPowerConfigManager(),
        valid_power_config_id,
        qnn::power::GraphState::INIT_START, qnn::power::GraphState::INIT_DONE,
        perf_config,
        logger_);
    RETURN_IF_NOT_OK(power_guard.SetPreRunHtpPerfStatus());

    for (auto& model_info : model_infos) {
      tp.SubmitJob([qnn_model = model_info.model.get(), &logger = logger_, res = &model_info.result] {
        *res = qnn_model->FinalizeGraphs(logger);
      });
    }
    tp.WaitForQueuedJobsToFinish();
    RETURN_IF_NOT_OK(power_guard.SetPostRunHtpPerf());
    end = std::chrono::steady_clock::now();
    total_finalize_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - finalize_start);

    // Join every worker before consuming results or moving model ownership.
    tp.Stop();

    for (auto& model_info : model_infos) {
      RETURN_IF_NOT_OK(std::move(model_info.result));

      auto qnn_model = std::move(model_info.model);
      if (!options_.prepare_only && !options_.prepare_and_load) {
        RETURN_IF_NOT_OK(qnn_model->SetupQnnInputOutput(logger_));
      }

      qnn_models_.emplace(model_info.model_name, std::move(qnn_model));

      auto node_compute_info = std::make_unique<QnnNodeComputeInfo>(*this);
      node_compute_infos[model_info.graph_idx] = node_compute_info.release();
    }
  }

  ORT_CXX_LOG(logger_,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("Total finalize time for all fused nodes: " + std::to_string(total_finalize_time.count()) + " ms").c_str());
#endif  // _WIN32

  return nullptr;
}

OrtStatus* QnnEp::CompileMultiSocOnnxModel(const OrtGraph** graphs,
                                           const OrtNode** fused_nodes,
                                           size_t count,
                                           OrtNodeComputeInfo** node_compute_infos) {
  // Iterate each SoC and compile.
  for (size_t idx = 0; idx < options_.htp_arch_per_soc.size(); ++idx) {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Compiling model for HTP arch " + std::to_string(options_.htp_arch_per_soc[idx]) +
                 " and SoC model " + std::to_string(options_.soc_model_per_soc[idx]) + ".")
                    .c_str());

    // Complete setup for device and context.
    ScopedPerSocQnnBackendSetup scoped_backend_setup(*this);
    RETURN_IF_NOT_OK(scoped_backend_setup.Init(idx));

    // Collect subgraph_traces once (on idx 0): the ONNX->QNN op mapping is the
    // same across SoCs, since which QNN op a node lowers to does not depend on arch.
    RETURN_IF_NOT_NULL(CompileOnnxModel(graphs,
                                        fused_nodes,
                                        count,
                                        node_compute_infos,
                                        options_.htp_graph_configs_per_soc[idx],
                                        /*collect_subgraph_traces=*/idx == 0));

    if (idx != options_.htp_arch_per_soc.size() - 1) {
      // `qnn_models_` and `node_compute_infos` are repeatedly set in each `CompileOnnxModel` call, where previous
      // values are not properly freed. Since we know multi-SoC preparation usecase could not run inference, these
      // objects are in fact useless.
      // Note that the objects in the last iteration are deliberately kept and guarded by `prepare_only` flag that
      // they will never be used.
      for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
        delete static_cast<QnnNodeComputeInfo*>(node_compute_infos[graph_idx]);
        node_compute_infos[graph_idx] = nullptr;
        qnn_models_.clear();
      }
    }

    // In multi-SoC weight sharing scenario, only add to DLC at the last session (i.e., `options_.stop_share_ep_contexts=1`).
    if (!options_.share_ep_contexts || options_.stop_share_ep_contexts) {
      RETURN_IF_NOT_NULL(qnn_backend_manager_->AddContextToDlc());
    }
  }

  return nullptr;
}

OrtStatus* QnnEp::CompileContextModel(const OrtGraph** graphs,
                                      const OrtNode** fused_nodes,
                                      size_t count,
                                      OrtNodeComputeInfo** node_compute_infos) {
  if (options_.enable_framework_op_trace) {
    ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO,
                "Framework op tracing requested but graph is loaded from EPContext "
                "(no fresh ComposeGraph) - no trace file will be written.");
  }

  // Collect graph and fused nodes names.
  std::vector<std::pair<std::string, std::string>> names;
  names.reserve(count);
  std::vector<std::unordered_map<std::string, std::string>> io_name_overrides_per_graph(count);

  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    const char* graph_name = nullptr;
    auto compile_status = ort_api.Node_GetName(fused_nodes[graph_idx], &graph_name);
    if (compile_status != nullptr) {
      ort_api.ReleaseStatus(compile_status);
      return ort_api.CreateStatus(ORT_EP_FAIL, "Failed to get fused node name.");
    }

    size_t num_nodes = 0;
    compile_status = ort_api.Graph_GetNumNodes(graphs[graph_idx], &num_nodes);
    if (compile_status != nullptr) {
      ort_api.ReleaseStatus(compile_status);
      return ort_api.CreateStatus(ORT_EP_FAIL, "Failed to get number of nodes in graph.");
    }

    std::vector<const OrtNode*> graph_nodes(num_nodes);
    compile_status = ort_api.Graph_GetNodes(graphs[graph_idx], graph_nodes.data(), graph_nodes.size());
    if (compile_status != nullptr) {
      ort_api.ReleaseStatus(compile_status);
      return ort_api.CreateStatus(ORT_EP_FAIL, "Failed to get graph nodes.");
    }

    const OrtNode* ep_context_node = graph_nodes[0];
    const char* ep_context_node_name = nullptr;
    compile_status = ort_api.Node_GetName(ep_context_node, &ep_context_node_name);
    if (compile_status != nullptr) {
      ort_api.ReleaseStatus(compile_status);
      return ort_api.CreateStatus(ORT_EP_FAIL, "Failed to get EP context node name.");
    }

    names.push_back(std::pair<std::string, std::string>(graph_name, ep_context_node_name));
    io_name_overrides_per_graph[graph_idx] = qnn::ParseIoNameOverrides(ep_context_node);
  }

  // Get QnnModel from EP shared contexts
  if (options_.share_ep_contexts && SharedContext::GetInstance().HasSharedQnnModels()) {
    bool has_all_graphs = true;
    for (const auto& name_pair : names) {
      if (!SharedContext::GetInstance().HasQnnModel(name_pair.second)) {
        has_all_graphs = false;
        ORT_CXX_LOG(logger_,
                    ORT_LOGGING_LEVEL_VERBOSE,
                    ("Graph: " + name_pair.second + " from EpContext node not found from shared EP contexts.").c_str());
        break;
      }
    }

    if (has_all_graphs) {
      for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
        auto qnn_model_shared = SharedContext::GetInstance().GetSharedQnnModel(names[graph_idx].second);
        if (qnn_model_shared == nullptr) {
          return ort_api.CreateStatus(ORT_EP_FAIL,
                                      ("Graph: " + names[graph_idx].second +
                                       " not found from shared EP contexts.")
                                          .c_str());
        }

        qnn::QnnModelContext context{
            /*ort_graph=*/*graphs[graph_idx],
            /*fused_node=*/*fused_nodes[graph_idx],
            /*logger=*/logger_,
            /*onnx_input_names=*/nullptr,
            /*onnx_output_names=*/nullptr,
            /*model_settings=*/nullptr,
            /*graph_configs=*/nullptr,
            /*tensor_name_overrides=*/io_name_overrides_per_graph[graph_idx].empty()
                ? nullptr
                : &io_name_overrides_per_graph[graph_idx],
            /*json_qnn_graph_path=*/{}};
        RETURN_IF_NOT_OK(qnn_model_shared->SetGraphInputOutputInfo(context));
        RETURN_IF_NOT_OK(qnn_model_shared->SetupQnnInputOutput(logger_));
        RETURN_IF_NOT_OK(qnn_model_shared->ApplyRuntimeGraphConfigs(options_.htp_graph_configs, logger_));
        qnn_models_.emplace(names[graph_idx].first, std::move(qnn_model_shared));

        auto node_compute_info = std::make_unique<QnnNodeComputeInfo>(*this);
        node_compute_infos[graph_idx] = node_compute_info.release();
      }

      return nullptr;
    }
  }

  // Table<EPContext node name, QnnModel>, the node name is the graph_meta_id (old) created from user model which used
  // to generate the EP context model for this session (created from an EP context model), the graph_meta_id is new
  qnn::QnnModelLookupTable qnn_models;

  std::vector<int> main_context_pos_list;
  RETURN_IF_NOT_OK(qnn::GetMainContextNode(graphs, count, ort_api, main_context_pos_list));
  uint32_t total_context_size = SafeInt<uint32_t>(main_context_pos_list.size());

  int64_t max_spill_fill_size = 0;

  // Adjust the main_context_pos_list, move the one with max spill fill buffer to the beginning
  // HTP spill fill buffer only works for multiple QNN contexts generated after QNN v2.28
  if (total_context_size > 1) {
    RETURN_IF_NOT_OK(qnn::TryGetMaxSpillFillSize(graphs,
                                                 ort_api,
                                                 total_context_size,
                                                 max_spill_fill_size,
                                                 main_context_pos_list));
  }

  // Figure out the EP context model path from session option
  std::basic_string<ORTCHAR_T> model_path = GetModelPathString(graphs[0], ort_api);
  std::basic_string<ORTCHAR_T> context_model_path;
  GetContextOnnxModelFilePath(options_.context_cache_path, model_path, context_model_path);

  // AOT Phase 2 sidecar discovery for profiling enrichment. Loaded here
  // (before any context binary is restored) so the lookup is on the backend
  // manager when the first profile extraction runs, ensuring InitCsvFile()
  // emits the `ONNX Source Ops` column and every NODE event row is annotated.
  if (options_.enable_framework_op_trace) {
    auto trace_path = qnn::DeriveTracePathFromContextModel(std::filesystem::path(context_model_path));
    std::error_code ec;
    if (std::filesystem::exists(trace_path, ec) && !ec) {
      qnn::OpTraceLookup loaded;
      if (qnn::LoadTraceLookupFromFile(trace_path, loaded, logger_)) {
        qnn_backend_manager_->GetProfilingManager().SetOpTraceLookup(std::move(loaded));
      }
    } else {
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO,
                  ("No sidecar op trace found at: " + trace_path.string() +
                   " - the `ONNX Source Ops` profiling CSV column will be present "
                   "(framework op trace was requested) but every NODE row's annotation "
                   "will be empty.")
                      .c_str());
    }
  }

  for (auto main_context_pos : main_context_pos_list) {
    // Create QNN context from the cached binary, deserialize the QNN graph from the binary
    RETURN_IF_NOT_OK(qnn::LoadQnnCtxFromOnnxGraph(graphs[main_context_pos],
                                                  ort_api,
                                                  context_model_path,
                                                  qnn_backend_manager_.get(),
                                                  qnn_models,
                                                  logger_,
                                                  max_spill_fill_size,
                                                  *io_dispatch_));
  }

  std::string graph_name;
  std::string ep_context_node_name;
  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    std::tie(graph_name, ep_context_node_name) = names[graph_idx];

    // Try to find the model using ep_context_node_name first, then try the main context node name
    auto qnn_model_it = qnn_models.find(ep_context_node_name);
    if (qnn_model_it == qnn_models.end()) {
      // For single graph contexts, the model might be stored with the main context node name
      qnn_model_it = qnn_models.find(names[main_context_pos_list[0]].second);
    }

    if (qnn_model_it == qnn_models.end()) {
      return ort_api.CreateStatus(ORT_EP_FAIL,
                                  (ep_context_node_name +
                                   " context node name not exists in table qnn_models.")
                                      .c_str());
    }

    auto qnn_model = std::move(qnn_model_it->second);
    qnn::QnnModelContext context{
        /*ort_graph=*/*graphs[graph_idx],
        /*fused_node=*/*fused_nodes[graph_idx],
        /*logger=*/logger_,
        /*onnx_input_names=*/nullptr,
        /*onnx_output_names=*/nullptr,
        /*model_settings=*/nullptr,
        /*graph_configs=*/nullptr,
        /*tensor_name_overrides=*/io_name_overrides_per_graph[graph_idx].empty()
            ? nullptr
            : &io_name_overrides_per_graph[graph_idx],
        /*json_qnn_graph_path=*/{}};
    RETURN_IF_NOT_OK(qnn_model->SetGraphInputOutputInfo(context));
    RETURN_IF_NOT_OK(qnn_model->SetupQnnInputOutput(logger_));
    RETURN_IF_NOT_OK(qnn_model->ApplyRuntimeGraphConfigs(options_.htp_graph_configs, logger_));

    // fused node name is QNNExecutionProvider_QNN_[hash_id]_[id]
    // the name here must be same with context->node_name in compute_info
    qnn_models_.emplace(graph_name, std::move(qnn_model));
    qnn_models.erase(qnn_model_it->first);

    auto node_compute_info = std::make_unique<QnnNodeComputeInfo>(*this);
    node_compute_infos[graph_idx] = node_compute_info.release();
  }

  if (options_.share_ep_contexts && qnn_models.size() > 0) {
    std::vector<std::unique_ptr<qnn::QnnModel>> shared_qnn_models;
    for (auto& [key, value] : qnn_models) {
      shared_qnn_models.push_back(std::move(qnn_models[key]));
    }
    std::string duplicate_graph_names;
    bool has_duplicate_graph = SharedContext::GetInstance().SetSharedQnnModel(std::move(shared_qnn_models),
                                                                              duplicate_graph_names);
    if (has_duplicate_graph) {
      return ort_api.CreateStatus(ORT_EP_FAIL,
                                  ("Duplicate graph names detect across sessions: " + duplicate_graph_names).c_str());
    }
  }

  return nullptr;
}

OrtStatus* QnnEp::CreateEPContextNodes(const OrtGraph* graph,
                                       const OrtNode** fused_nodes,
                                       size_t count,
                                       OrtNode** ep_context_nodes) {
  std::unique_ptr<unsigned char[]> context_buffer = nullptr;
  uint64_t buffer_size = 0;
  uint64_t max_spill_fill_buffer_size = 0;

  auto get_buffer_and_spill_fill_size = [&qnn_backend_manager = qnn_backend_manager_,
                                         &enable_spill_fill_buffer = options_.enable_spill_fill_buffer](
                                            bool is_multi_soc_buffer,
                                            std::unique_ptr<unsigned char[]>& buffer,
                                            uint64_t& buffer_size,
                                            uint64_t& spill_fill_size) {
    unsigned char* raw_buffer = nullptr;
    RETURN_IF_ERROR(qnn_backend_manager->GetContextBinaryBuffer(is_multi_soc_buffer,
                                                                &raw_buffer,
                                                                buffer_size));
    buffer.reset(raw_buffer);
    if (enable_spill_fill_buffer) {
      RETURN_IF_ERROR(qnn_backend_manager->GetMaxSpillFillBufferSize(buffer.get(),
                                                                     buffer_size,
                                                                     is_multi_soc_buffer,
                                                                     spill_fill_size));
    }

    return Ort::Status();
  };

  // In shared EP context scenario, context binary is only saved to file in the last session, and thus the buffer and
  // its size are in fact useless before the last session. For multi-SoC weight sharing, skip acquiring them before the
  // last session as DLC buffer is not ready yet. Although it could as well apply to single SoC case, maintain the
  // original behavior to avoid unexpected regression.
  if (options_.enable_multi_soc_ep_context && options_.share_ep_contexts && !options_.stop_share_ep_contexts) {
    // In non-last session multi-SoC weight sharing, contexts are not yet added to DLC and thus no DLC buffer to get
    // max spill-fill size from. Manually iterate through all contexts here instead.
    if (options_.enable_spill_fill_buffer) {
      for (size_t idx = 0; idx < options_.htp_arch_per_soc.size(); ++idx) {
        ScopedPerSocQnnBackendSetup scoped_backend_setup(*this);
        RETURN_IF_NOT_OK(scoped_backend_setup.Init(idx));

        std::unique_ptr<unsigned char[]> per_soc_buffer = nullptr;
        uint64_t per_soc_buffer_size = 0;
        uint64_t per_soc_spill_fill_size = 0;
        RETURN_IF_NOT_OK(get_buffer_and_spill_fill_size(/*is_multi_soc_buffer=*/false,
                                                        per_soc_buffer,
                                                        per_soc_buffer_size,
                                                        per_soc_spill_fill_size));

        max_spill_fill_buffer_size = std::max(per_soc_spill_fill_size, max_spill_fill_buffer_size);
      }
    }
  } else {
    RETURN_IF_NOT_OK(get_buffer_and_spill_fill_size(options_.enable_multi_soc_ep_context,
                                                    context_buffer,
                                                    buffer_size,
                                                    max_spill_fill_buffer_size));
  }

  // Figure out the EP context model path from session option
  std::basic_string<ORTCHAR_T> model_path = GetModelPathString(graph, ort_api);
  std::basic_string<ORTCHAR_T> context_model_path;
  GetContextOnnxModelFilePath(options_.context_cache_path, model_path, context_model_path);

  RETURN_IF_NOT_OK(qnn::CreateEPContextNodes(fused_nodes,
                                             count,
                                             ep_context_nodes,
                                             ort_api,
                                             model_editor_api,
                                             context_buffer.get(),
                                             buffer_size,
                                             qnn_backend_manager_->GetSdkVersion(),
                                             qnn_models_,
                                             context_model_path,
                                             options_.context_embed_mode,
                                             max_spill_fill_buffer_size,
                                             logger_,
                                             options_.share_ep_contexts,
                                             options_.stop_share_ep_contexts,
                                             name_,
                                             tensor_name_overrides_,
                                             options_.enable_multi_soc_ep_context,
                                             *io_dispatch_));

  // Get V2 compatibility info for later query in GetCompiledModelCompatibilityInfo.
  qnn::QnnCompatibilityInfoV2& info_v2 = std::get<qnn::QnnCompatibilityInfoV2>(compatibility_info_.info);
  if (options_.enable_multi_soc_ep_context) {
    // Manually set per-SoC configs here as QnnBackendManager did not record this info.
    info_v2.htp_archs.reserve(options_.htp_arch_per_soc.size());
    std::transform(options_.htp_arch_per_soc.begin(),
                   options_.htp_arch_per_soc.end(),
                   std::back_inserter(info_v2.htp_archs),
                   [](QnnHtpDevice_Arch_t htp_arch) { return static_cast<uint32_t>(htp_arch); });

    info_v2.soc_models = options_.soc_model_per_soc;

    info_v2.vtcm_mbs.reserve(options_.htp_graph_configs_per_soc.size());
    std::transform(options_.htp_graph_configs_per_soc.begin(),
                   options_.htp_graph_configs_per_soc.end(),
                   std::back_inserter(info_v2.vtcm_mbs),
                   [](const qnn::HtpGraphConfigs_t& config) { return static_cast<uint32_t>(config.vtcm_size_in_mb); });
  } else {
    // Manually set VTCM size here as it is not passed into QnnBackendManager.
    info_v2.vtcm_mbs.push_back(static_cast<uint32_t>(options_.htp_graph_configs.vtcm_size_in_mb));
  }

  Ort::Status status = qnn_cache_compatibility_manager_->GetCompatibilityInfo(compatibility_info_);
  if (!status.IsOK()) {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_WARNING,
                ("Failed to get compatibility info. " + status.GetErrorMessage()).c_str());
  }

  if (options_.share_ep_contexts &&
      !options_.stop_share_ep_contexts &&  // load-bearing: prevents re-publishing after the ctor terminator reset
      nullptr == SharedContext::GetInstance().GetSharedQnnBackendManager()) {
    if (!SharedContext::GetInstance().SetSharedQnnBackendManager(qnn_backend_manager_)) {
      return ort_api.CreateStatus(ORT_EP_FAIL, "Failed to set shared QnnBackendManager.");
    }
  }

  return nullptr;
}

OrtStatus* QnnEp::CompileDlcContextModel(OrtEp* this_ptr,
                                         const OrtGraph** graphs,
                                         const OrtNode** fused_nodes,
                                         size_t count,
                                         OrtNodeComputeInfo** node_compute_infos) {
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);
  if (ep->options_.enable_framework_op_trace) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_INFO,
                "Framework op tracing requested but graph is loaded from EPContext "
                "(no fresh ComposeGraph) - no trace file will be written.");
  }

  std::basic_string<ORTCHAR_T> model_path = GetModelPathString(graphs[0], ep->ort_api);
  std::basic_string<ORTCHAR_T> context_model_path;
  GetContextOnnxModelFilePath(ep->options_.context_cache_path, model_path, context_model_path);
  std::filesystem::path parent_path = std::filesystem::path(context_model_path).parent_path();

  // Extract the DLC information
  std::string dlc_path;
  RETURN_IF_NOT_OK(qnn::GetEpContextDlcPath(graphs, count, ep->ort_api, dlc_path));
  std::filesystem::path dlc_extracted_path;
  RETURN_IF_NOT_OK(qnn::ResolveEpContextDlcPath(parent_path, dlc_path, dlc_extracted_path));

  // Populate the Genie APIs
  const GenieApi& genie_api_ = ep->genie_api_loader_->Get();

  // NOTE: We will have only one node in the fused graph --> Ep_context_node
  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    const OrtNode* fused_node = fused_nodes[graph_idx];

    // Build everything you can at compile time
    auto builder = std::make_shared<GenieNodeBuilder>();
    builder->api = &genie_api_;
    builder->dlc_path = dlc_extracted_path.string();
    RETURN_IF_NOT_NULL(ep->ort_api.Node_GetNumInputs(fused_node, &(builder->num_inputs)));
    RETURN_IF_NOT_NULL(ep->ort_api.Node_GetNumOutputs(fused_node, &(builder->num_outputs)));

    auto node_compute_info = std::make_unique<GenieNodeComputeInfo>(*ep, builder);
    node_compute_infos[graph_idx] = node_compute_info.release();
  }
  return nullptr;
}

void QnnEp::AppendSingleSocTrace() {
  const auto backend_info = GetSelectedBackendInfo();
  // Single-SoC path: encode from live backend state.
  if (qnn::IsNpuBackend(backend_info.backend_type)) {
    op_trace_builder_.AppendSoc(backend_info.htp_arch, backend_info.soc_model, options_.device_id);
  } else {
    // Non-NPU backends have no arch/soc_model; pass the QNN "unknown" sentinels.
    op_trace_builder_.AppendSoc(QNN_HTP_DEVICE_ARCH_NONE, QNN_SOC_MODEL_UNKNOWN, options_.device_id);
  }
}

void QnnEp::AppendMultiSocTraces() {
  // One SocTrace per configured (htp_arch, soc_model) entry, from the member arrays.
  for (size_t idx = 0; idx < options_.htp_arch_per_soc.size(); ++idx) {
    op_trace_builder_.AppendSoc(options_.htp_arch_per_soc[idx], options_.soc_model_per_soc[idx], options_.device_id);
  }
}

QnnEp::SelectedBackendInfo QnnEp::GetSelectedBackendInfo() const {
  return {backend_manager_->GetBackendType(),
          backend_manager_->GetHtpArch(),
          backend_manager_->GetSocModel()};
}

qnn::QnnBackendType QnnEp::GetSelectedBackendType() const {
  return GetSelectedBackendInfo().backend_type;
}

void QnnEp::WriteFrameworkOpTrace(const OrtGraph* primary_graph) {
  std::string model_name = std::filesystem::path(GetModelPathString(primary_graph, ort_api)).filename().u8string();
  op_trace_builder_.FinalizeAndWrite(model_name,
                                     qnn::QnnBackendTypeToString(GetSelectedBackendType()),
                                     std::filesystem::path(options_.framework_op_trace_dir) / "qnn_op_trace.json",
                                     logger_);
}

OrtStatus* ORT_API_CALL QnnEp::CompileImpl(_In_ OrtEp* this_ptr,
                                           _In_ const OrtGraph** graphs,
                                           _In_ const OrtNode** fused_nodes,
                                           _In_ size_t count,
                                           _Out_writes_all_(count) OrtNodeComputeInfo** node_compute_infos,
                                           _Out_writes_(count) OrtNode** ep_context_nodes) noexcept {
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);

  // Early fail without actual compile and make session initialization immediately terminate.
  if (ep->has_unsupported_nodes_wo_cpu_fallback_) {
    // Write collected trace(s) before early fail.
    if (ep->options_.enable_framework_op_trace && count > 0) {
      if (ep->options_.enable_multi_soc_ep_context) {
        ep->AppendMultiSocTraces();
      } else {
        ep->AppendSingleSocTrace();
      }
      ep->WriteFrameworkOpTrace(graphs[0]);
    }

    return ep->ort_api.CreateStatus(ORT_EP_FAIL,
                                    "User disabled CPU EP fallback but not all nodes are supported by QNN-EP.");
  }

#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    return ep->CompileQairtModels(graphs, fused_nodes, count, node_compute_infos, ep_context_nodes);
  }
#endif

  if (qnn::IsOrtGraphHasCtxNode(graphs, count, ep->ort_api)) {
    if (ep->options_.prepare_and_load) {
      ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_WARNING,
                  "prepare_and_load=1 is ignored because the input model is already a pre-compiled context model. "
                  "The model will be loaded directly via the AOT path.");
    }
    if (ep->options_.enable_htp_graph_splitting) {
      ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_WARNING,
                  "enable_htp_graph_splitting=1 has no effect because the input model is already a pre-compiled "
                  "context binary. Graph splitting is applied at context creation time, not at load time.");
    }
    uint32_t htp_power_config_id = 0;
    bool power_config_valid = ep->GetHtpPowerConfigId(htp_power_config_id);
    qnn::power::HtpPerfConfig_t perf_config{htp_power_config_id, ep->options_.htp_performance_mode, ep->options_.rpc_polling_time, ep->options_.rpc_control_latency};
    qnn::HtpPowerStateGuard power_guard(
        &ep->qnn_backend_manager_->GetHtpPowerConfigManager(),
        power_config_valid,
        qnn::power::GraphState::INIT_START, qnn::power::GraphState::INIT_DONE,
        perf_config,
        ep->logger_);
    RETURN_IF_NOT_OK(power_guard.SetPreRunHtpPerfStatus());
    auto status = ep->CompileContextModel(graphs, fused_nodes, count, node_compute_infos);
    RETURN_IF_NOT_OK(power_guard.SetPostRunHtpPerf());
    return status;
  } else if (qnn::IsOrtGraphHasDlcCtxNode(graphs, count, ep->ort_api)) {
    uint32_t htp_power_config_id = 0;
    bool power_config_valid = ep->GetHtpPowerConfigId(htp_power_config_id);
    qnn::power::HtpPerfConfig_t perf_config{htp_power_config_id, ep->options_.htp_performance_mode, ep->options_.rpc_polling_time, ep->options_.rpc_control_latency};
    qnn::HtpPowerStateGuard power_guard(
        &ep->qnn_backend_manager_->GetHtpPowerConfigManager(),
        power_config_valid,
        qnn::power::GraphState::INIT_START, qnn::power::GraphState::INIT_DONE,
        perf_config,
        ep->logger_);
    RETURN_IF_NOT_OK(power_guard.SetPreRunHtpPerfStatus());
    auto status = ep->CompileDlcContextModel(this_ptr, graphs, fused_nodes, count, node_compute_infos);
    RETURN_IF_NOT_OK(power_guard.SetPostRunHtpPerf());
    return status;
  }

#if defined(_WIN32) && QNN_ARCH_ARM64
  auto compile_start = std::chrono::steady_clock::now();
#endif

  // NOTE: the HTP perf boost is applied inside CompileOnnxModel, scoped tightly around
  // graphFinalize() (the accelerator-side work) rather than the whole compile. This keeps
  // the HTP relaxed during host-side graph composition, and -- unlike a guard here -- works
  // for the multi-SoC path, where the valid perf config id only exists per-SoC (created by
  // ScopedPerSocQnnBackendSetup::Init), not at this point.
  OrtStatus* compile_status = nullptr;
  if (!ep->options_.enable_multi_soc_ep_context) {
    compile_status = ep->CompileOnnxModel(graphs,
                                          fused_nodes,
                                          count,
                                          node_compute_infos,
                                          ep->options_.htp_graph_configs,
                                          /*collect_subgraph_traces=*/true);
  } else {
    compile_status = ep->CompileMultiSocOnnxModel(graphs, fused_nodes, count, node_compute_infos);
  }

  RETURN_IF_NOT_NULL(compile_status);

  // NOTE: onnx_graph_io_ cleanup is deferred to after the prepare_and_load reload block
  // (which needs the names for I/O mapping). tensor_name_overrides_ must NOT be cleared here;
  // it is read by CreateEPContextNodes below to serialize io_name_overrides into the EPContext model.

  // Framework op trace: record SoC trace(s), then finalize and write.
  if (ep->options_.enable_framework_op_trace) {
    if (ep->options_.enable_multi_soc_ep_context) {
      ep->AppendMultiSocTraces();
    } else {
      ep->AppendSingleSocTrace();
    }
    ep->WriteFrameworkOpTrace(graphs[0]);
  }

  if (ep->options_.context_cache_enabled) {
    RETURN_IF_NOT_NULL(ep->CreateEPContextNodes(graphs[0], fused_nodes, count, ep_context_nodes));
  }

  // Clean up tensor_name_overrides_ now that CreateEPContextNodes has serialized it.
  ep->tensor_name_overrides_.clear();

#if defined(_WIN32) && QNN_ARCH_ARM64
  auto end = std::chrono::steady_clock::now();
  auto total_compile_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - compile_start);
  ORT_CXX_LOG(ep->logger_,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("Total compile time for all fused nodes: " + std::to_string(total_compile_time.count()) + " ms").c_str());
#endif

  // After compilation timing: reload compiled context for multi-PD inference if requested.
  // Runs after the timing window intentionally — reload is post-compile work.
  if (ep->options_.prepare_and_load) {
    RETURN_IF_NOT_NULL(ep->ReloadCompiledContext(graphs, fused_nodes, count));
  }

  // Clean up transient GetCapability→Compile state.
  // onnx_graph_io_ is deferred to here because ReloadCompiledContext needs it.
  ep->onnx_graph_io_.reset();

  if (ep->options_.prepare_only) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_INFO,
                "prepare_only mode: context saved. Releasing QNN device resources.");
#if defined(_WIN32)
    if (ep->callback_ETWSink_provider_) {
      // Unregistration waits for active callbacks before releasing the backend they use.
      qnn::QnnTelemetry::Instance().UnregisterInternalCallback(ep->callback_ETWSink_provider_);
      ep->callback_ETWSink_provider_ = nullptr;
    }
#endif
    ep->qnn_models_.clear();
    if (ep->retain_compiler_backend_ &&
        ep->qnn_backend_manager_->GetQnnBackendType() == qnn::QnnBackendType::HTP &&
        ep->qnn_backend_manager_->GetQnnSerializerConfig() == nullptr) {
      // Drop model resources, but preserve HTP's warmed-up Prepare state across
      // sessions so subsequent compilations do not reload a DLL after lockdown.
      RETURN_IF_NOT_OK(ep->qnn_backend_manager_->ReleaseContext());
      ep->factory_.RetainCompilerBackend(ep->qnn_backend_manager_);
      ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_INFO,
                  "prepare_only mode: compiler backend retained until EP unregistration.");
    }
    // Both pointers share ownership of the selected QNN manager.
    ep->backend_manager_.reset();
    ep->qnn_backend_manager_.reset();
  }

  return nullptr;
}

OrtStatus* QnnEp::ReloadCompiledContext(const OrtGraph** graphs,
                                        const OrtNode** fused_nodes,
                                        size_t count) {
  ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO,
              "prepare_and_load mode: reloading compiled context for multi-PD inference.");

  // 1. Extract the compiled context binary (while compile context is still alive).
  //    Wrap immediately in unique_ptr so the buffer is freed on all return paths (RAII).
  uint64_t buffer_size = 0;
  unsigned char* raw_context_buffer = nullptr;
  Ort::Status get_buf_status = qnn_backend_manager_->GetContextBinaryBuffer(
      /*is_multi_soc_buffer=*/false, &raw_context_buffer, buffer_size);
  if (!get_buf_status.IsOK()) {
    return ort_api.CreateStatus(ORT_EP_FAIL,
                                ("prepare_and_load: Failed to extract context binary buffer: " +
                                 std::string(get_buf_status.GetErrorMessage()))
                                    .c_str());
  }
  std::unique_ptr<unsigned char[]> context_buffer(raw_context_buffer);
  if (buffer_size == 0) {
    return ort_api.CreateStatus(ORT_EP_FAIL,
                                "prepare_and_load: Context binary buffer is empty.");
  }

  // 2. Collect fused node names before clearing models.
  InlinedVector<std::string> fused_node_names;
  fused_node_names.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const char* node_name = nullptr;
    auto st = ort_api.Node_GetName(fused_nodes[i], &node_name);
    if (st != nullptr) {
      ort_api.ReleaseStatus(st);
      return ort_api.CreateStatus(ORT_EP_FAIL, "prepare_and_load: Failed to get fused node name.");
    }
    fused_node_names.emplace_back(node_name);
  }

  // 3. Clear compile-time QNN models (drops compile-time graph handles).
  qnn_models_.clear();

  // 4. Release the compile-time QNN context (frees single-PD HW allocation).
  Ort::Status release_status = qnn_backend_manager_->ReleaseContext();
  if (!release_status.IsOK()) {
    return ort_api.CreateStatus(ORT_EP_FAIL,
                                ("prepare_and_load: ReleaseContext failed: " +
                                 std::string(release_status.GetErrorMessage()))
                                    .c_str());
  }

  // 5. Load from the in-memory binary buffer via AOT path (multi-PD).
  std::unordered_map<std::string, std::unique_ptr<qnn::QnnModel>> loaded_models;
  Ort::Status load_status = qnn_backend_manager_->LoadCachedQnnContextFromBuffer(
      reinterpret_cast<char*>(context_buffer.get()),
      buffer_size,
      "",  // no file path needed for in-memory load
      fused_node_names[0],
      loaded_models,
      0,
      *io_dispatch_);
  if (!load_status.IsOK()) {
    return ort_api.CreateStatus(ORT_EP_FAIL,
                                ("prepare_and_load: Failed to reload context: " +
                                 std::string(load_status.GetErrorMessage()))
                                    .c_str());
  }

  // 6. Wire up loaded models: SetGraphInputOutputInfo + SetupQnnInputOutput.
  for (size_t graph_idx = 0; graph_idx < count; ++graph_idx) {
    const std::string& fused_node_name = fused_node_names[graph_idx];

    auto model_it = loaded_models.find(fused_node_name);
    if (model_it == loaded_models.end()) {
      // For single-graph case or when QNN uses different internal names,
      // take the only available model if there is exactly one.
      if (loaded_models.size() == 1 && count == 1) {
        model_it = loaded_models.begin();
      } else {
        return ort_api.CreateStatus(ORT_EP_FAIL,
                                    ("prepare_and_load: No loaded model found for fused node: " +
                                     fused_node_name)
                                        .c_str());
      }
    }

    auto qnn_model = std::move(model_it->second);
    loaded_models.erase(model_it);

    const auto& onnx_input_names = onnx_graph_io_->inputs;
    const auto& onnx_output_names = onnx_graph_io_->outputs;

    RETURN_IF_NOT_OK(qnn_model->SetGraphInputOutputInfo(
        qnn::QnnModelContext{*graphs[graph_idx], *fused_nodes[graph_idx], logger_,
                             &onnx_input_names, &onnx_output_names,
                             nullptr, nullptr, nullptr, std::string{}}));
    RETURN_IF_NOT_OK(qnn_model->SetupQnnInputOutput(logger_));

    qnn_models_.emplace(fused_node_name, std::move(qnn_model));
  }

  ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO,
              "prepare_and_load mode: context reload complete. Session is ready for inference.");
  return nullptr;
}

void ORT_API_CALL QnnEp::ReleaseNodeComputeInfosImpl(OrtEp* this_ptr,
                                                     OrtNodeComputeInfo** node_compute_infos,
                                                     size_t num_node_compute_infos) noexcept {
  ORT_UNUSED_PARAMETER(this_ptr);
  for (size_t idx = 0; idx < num_node_compute_infos; ++idx) {
    // All derived types share QnnNodeComputeInfoBase, which provides the virtual destructor
    // required to safely delete through the OrtNodeComputeInfo C-API base.
    delete static_cast<QnnNodeComputeInfoBase*>(node_compute_infos[idx]);
  }
}

OrtStatus* ORT_API_CALL QnnEp::GetPreferredDataLayoutImpl(_In_ OrtEp* this_ptr,
                                                          _Out_ OrtEpDataLayout* preferred_data_layout) noexcept {
  ORT_UNUSED_PARAMETER(this_ptr);
  *preferred_data_layout = OrtEpDataLayout::OrtEpDataLayout_NHWC;
  return nullptr;
}

OrtStatus* ORT_API_CALL QnnEp::ShouldConvertDataLayoutForOpImpl(_In_ OrtEp* this_ptr,
                                                                _In_z_ const char* domain,
                                                                _In_z_ const char* op_type,
                                                                _In_ OrtEpDataLayout target_data_layout,
                                                                _Outptr_ int* should_convert) noexcept {
  ORT_UNUSED_PARAMETER(this_ptr);
  ORT_UNUSED_PARAMETER(target_data_layout);

  *should_convert = -1;

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "Upsample") {
    // Upsample is translated to QNN's Resize, which requires the NHWC layout for processing.
    *should_convert = 1;
  }

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "GroupNormalization") {
    // GroupNormalization is translated to QNN's GroupNorm, which requires the NHWC layout for processing.
    *should_convert = 1;
  }

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "RoiAlign") {
    // RoiAlign is translated to QNN's RoiAlign, which requires the NHWC layout for processing.
    *should_convert = 1;
  }

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "MaxRoiPool") {
    // MaxRoiPool is decomposed into StridedSlice/ReduceMax/Concat, which require the NHWC layout
    // for processing.
    *should_convert = 1;
  }

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "LpPool") {
    // LpPool is translated to a QNN AvgPool-based decomposition, which requires the NHWC layout
    // for processing.
    *should_convert = 1;
  }

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "QLinearConv") {
    // QLinearConv's activation is a bare quantized integer graph input whose quant params live in
    // the x_scale/x_zero_point op inputs, not as tensor metadata. If ORT's layout transformer were
    // allowed to insert a Transpose on that activation, the Transpose would be a plain uint8/int8
    // node with no quant params, which HTP rejects. So suppress ORT's layout transform here; the
    // QLinearConv builder performs the NCHW<->NHWC transposition internally with quant params
    // attached to every tensor (same strategy as DQConvIntegerFusion for ConvInteger).
    *should_convert = 0;
  }

  if (std::string(domain) == kOnnxDomain && std::string(op_type) == "ConvInteger") {
    // DQConvIntegerFusion handles NCHW->NHWC transposition internally via QNN Transpose ops.
    // Suppress ORT's layout transformer so it does not rewrite ConvInteger to kMSInternalNHWCDomain,
    // which would break the fusion's pattern-matching on the second GetCapability pass.
    *should_convert = 0;
  }

  return nullptr;
}

void QnnEp::GetPerThreadHtpPowerConfigs(qnn::PerThreadHtpPowerConfigs_t& per_thread_htp_power_configs,
                                        const ::OrtRunOptions* run_options) {
  qnn::HtpPerformanceMode pre_run_htp_performance_mode = qnn::HtpPerformanceMode::kHtpDefault;
  qnn::HtpPerformanceMode post_run_htp_performance_mode = qnn::HtpPerformanceMode::kHtpDefault;

  const char* htp_perf_mode = nullptr;
  htp_perf_mode = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnPerfMode);
  if (htp_perf_mode != nullptr) {
    ParseHtpPerformanceMode(htp_perf_mode, pre_run_htp_performance_mode, logger_);
  }

  htp_perf_mode = nullptr;
  htp_perf_mode = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnPerfModePostRun);
  if (htp_perf_mode != nullptr) {
    ParseHtpPerformanceMode(htp_perf_mode, post_run_htp_performance_mode, logger_);
  }

  const char* rpc_latency = nullptr;
  rpc_latency = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnRpcControlLatency);
  uint32_t rpc_control_latency = 0;
  if (rpc_latency != nullptr) {
    if (TryParseInteger(rpc_latency, rpc_control_latency)) {
      per_thread_htp_power_configs.rpc_control_latency = rpc_control_latency;

      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_VERBOSE, (std::string("rpc_control_latency: ") + rpc_latency).c_str());
    } else {
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_WARNING,
                  (std::string("Invalid rpc_control_latency: '") + rpc_latency + "'. Ignoring.").c_str());
      per_thread_htp_power_configs.rpc_control_latency = options_.rpc_control_latency;
    }
  } else {
    per_thread_htp_power_configs.rpc_control_latency = options_.rpc_control_latency;
  }

  // This ensures that rpc polling time is always set to a value
  per_thread_htp_power_configs.rpc_polling_time = qnn::kDisableRpcPolling;

  if (qnn::HtpPerformanceMode::kHtpDefault != dynamic_htp_performance_mode_) {
    // reset perf mode, rpc control latency and rpc polling time to dynamic perf mode values
    per_thread_htp_power_configs.default_perf_mode = dynamic_htp_performance_mode_;
    per_thread_htp_power_configs.rpc_polling_time = dynamic_rpc_polling_time_;
  } else if (qnn::HtpPerformanceMode::kHtpDefault != options_.htp_performance_mode) {
    per_thread_htp_power_configs.default_perf_mode = options_.htp_performance_mode;
    per_thread_htp_power_configs.rpc_polling_time = options_.rpc_polling_time;
  }

  if (qnn::HtpPerformanceMode::kHtpDefault != pre_run_htp_performance_mode) {
    per_thread_htp_power_configs.pre_run_perf_mode = pre_run_htp_performance_mode;
    // rpc polling time will only be updated with perf mode changes
    if (qnn::HtpPerformanceMode::kHtpBurst == pre_run_htp_performance_mode) {
      per_thread_htp_power_configs.rpc_polling_time = 9999;
    }
  }

  if (qnn::HtpPerformanceMode::kHtpDefault != post_run_htp_performance_mode) {
    per_thread_htp_power_configs.post_run_perf_mode = post_run_htp_performance_mode;
  }
}

OrtStatus* ORT_API_CALL QnnEp::OnRunStartImpl(_In_ OrtEp* this_ptr, _In_ const ::OrtRunOptions* run_options) noexcept {
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);
#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    return ep->OnQairtRunStart(run_options);
  }
#endif

  if (ep->options_.prepare_only) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_VERBOSE,
                "Skipping OnRunStart in enable_htp_prepare_only mode.");
    return nullptr;
  }

  auto backend_type = ep->qnn_backend_manager_->GetQnnBackendType();
  if (qnn::QnnBackendType::HTP != backend_type && qnn::QnnBackendType::DSP != backend_type) {
    return nullptr;
  }

  uint32_t htp_power_config_id = 0;
  if (ep->GetHtpPowerConfigId(htp_power_config_id)) {
    auto thread_id = std::this_thread::get_id();
    qnn::PerThreadHtpPowerConfigs_t per_thread_htp_power_configs;
    ep->GetPerThreadHtpPowerConfigs(per_thread_htp_power_configs, run_options);
    per_thread_htp_power_configs.power_config_id = htp_power_config_id;
    RETURN_IF_ERROR(ep->qnn_backend_manager_->AddPerThreadHtpPowerConfigMapping(thread_id,
                                                                                per_thread_htp_power_configs));
  }

  const char* lora_config = nullptr;
  lora_config = ep->ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnLoraConfig);
  if (lora_config != nullptr) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_VERBOSE, (std::string("lora_config: ") + lora_config).c_str());
    RETURN_IF_NOT_OK(ep->qnn_backend_manager_->ParseLoraConfig(lora_config));
  }

  return nullptr;
}

OrtStatus* ORT_API_CALL QnnEp::OnRunEndImpl(_In_ OrtEp* this_ptr,
                                            _In_ const ::OrtRunOptions* /*run_options*/,
                                            _In_ bool /*sync_stream*/) noexcept {
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);
#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    return nullptr;
  }
#endif

  if (ep->options_.prepare_only) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_VERBOSE,
                "Skipping OnRunEnd in enable_htp_prepare_only mode.");
    return nullptr;
  }

  auto backend_type = ep->qnn_backend_manager_->GetQnnBackendType();
  if (qnn::QnnBackendType::HTP != backend_type && qnn::QnnBackendType::DSP != backend_type) {
    return nullptr;
  }

  uint32_t htp_power_config_id;
  if (ep->GetHtpPowerConfigId(htp_power_config_id)) {
    auto thread_id = std::this_thread::get_id();
    ep->qnn_backend_manager_->RemovePerThreadHtpPowerConfigMapping(thread_id);
  }

  return nullptr;
}

OrtStatus* ORT_API_CALL QnnEp::CreateAllocatorImpl(_In_ OrtEp* this_ptr,
                                                   _In_ const OrtMemoryInfo* memory_info,
                                                   _Outptr_result_maybenull_ OrtAllocator** allocator) noexcept {
  *allocator = nullptr;
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);
#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    // The factory advertises this host allocator independently of the SDK backend.
    // ORT requires an allocator for advertised memory even when zero-copy binding is disabled.
    if (memory_info && ep->ort_api.MemoryInfoGetDeviceMemType(memory_info) == OrtDeviceMemoryType_HOST_ACCESSIBLE)
      return qnn::HtpSharedMemoryAllocator::Create(ep->ort_api, memory_info, allocator);
    return nullptr;
  }
#endif

  if (memory_info == nullptr) {
    return nullptr;
  }

#ifdef _WIN32
  const auto create_dx12_allocator = [&]() -> OrtStatus* {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_INFO, "Creating Dx12SharedMemoryAllocator.");

    OrtStatus* status = nullptr;
    auto dx12_allocator = std::make_unique<qnn::Dx12SharedMemoryAllocator>(memory_info, status);

    if (status != nullptr) {
      return status;
    }

    *allocator = dx12_allocator.release();
    return nullptr;
  };
#endif

  if (qnn::IsHtpSharedMemoryAllocator(ep->qnn_allocator_type_)) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_INFO, "Creating HtpSharedMemoryAllocator.");
    return qnn::HtpSharedMemoryAllocator::Create(ep->ort_api, memory_info, allocator);
  }
#ifdef _WIN32
  else if (qnn::IsDx12SharedMemoryAllocator(ep->qnn_allocator_type_)) {
    return create_dx12_allocator();
  }
#endif  // _WIN32
  else if (ep->ort_api.MemoryInfoGetDeviceMemType(memory_info) == OrtDeviceMemoryType_HOST_ACCESSIBLE) {
#ifdef _WIN32
    // Allocator metadata remains on an OrtEpDevice after the first opted-in
    // session. Keep later GPU sessions backend-correct without enabling binding.
    if (ep->qnn_backend_manager_->GetQnnBackendType() == qnn::QnnBackendType::GPU) {
      return create_dx12_allocator();
    }
#endif
    // The factory advertises QnnHtpShared so OrtEnv can create it before a
    // session exists. A session that did not opt into zero-copy may still ask
    // for that allocator explicitly; create it without changing this session's
    // default memory device or QNN memhandle binding policy.
    return qnn::HtpSharedMemoryAllocator::Create(ep->ort_api, memory_info, allocator);
  }
  return nullptr;
}

OrtStatus* ORT_API_CALL QnnEp::SetDynamicOptionsImpl(_In_ OrtEp* this_ptr,
                                                     _In_reads_(num_options) const char* const* option_keys,
                                                     _In_reads_(num_options) const char* const* option_values,
                                                     _In_ size_t num_options) noexcept {
  QnnEp* ep = static_cast<QnnEp*>(this_ptr);
#ifdef USE_QAIRT_API
  if (ep->qairt_backend_manager_) {
    return num_options ? ep->ort_api.CreateStatus(ORT_EP_FAIL, "QAIRT dynamic options require backend-extension support.")
                       : nullptr;
  }
#endif

  if (ep->options_.prepare_only) {
    ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_WARNING,
                "SetDynamicOptions is a no-op in enable_htp_prepare_only mode.");
    return nullptr;
  }

  for (size_t opt_idx = 0; opt_idx < num_options; ++opt_idx) {
    std::string key(option_keys[opt_idx]);
    std::string value(option_values[opt_idx]);

    if (key == "kvcache_rewind") {
      uint64_t rewind_value = 0;
      if (!TryParseInteger(value, rewind_value)) {
        ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_ERROR, ("Invalid kvcache_rewind value: " + value).c_str());
        return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Invalid kvcache_rewind value.");
      }
      if (!(ep->genie_backend_manager_)) {
        ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_ERROR, ("Invalid EP Workload Type: " + value).c_str());
        return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Genie Execution Not Set.");
      }
      ep->genie_kv_cache_rewind_.store(rewind_value, std::memory_order_release);
    } else if (key == kOrtEpDynamicOptionsWorkloadType) {
      if (value == "Default") {
        RETURN_IF_NOT_OK(ep->qnn_backend_manager_->ResetContextPriority());
      } else if (value == "Efficient") {
        RETURN_IF_NOT_OK(ep->qnn_backend_manager_->SetContextPriority(qnn::ContextPriority::LOW));
      } else {
        ORT_CXX_LOG(ep->logger_, ORT_LOGGING_LEVEL_ERROR, ("Invalid EP Workload Type: " + value).c_str());
        return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Invalid EP Workload Type.");
      }
    } else if (key == kOrtEpDynamicOptionsQnnHtpPerformanceMode) {
      auto backend_type = ep->qnn_backend_manager_->GetQnnBackendType();
      if (qnn::QnnBackendType::HTP != backend_type && qnn::QnnBackendType::DSP != backend_type) {
        return nullptr;
      }
      qnn::HtpPerformanceMode htp_performance_mode = qnn::HtpPerformanceMode::kHtpDefault;
      ParseHtpPerformanceMode(value, htp_performance_mode, ep->logger_);
      // Dynamic HTP performance mode is used for performance setting for execute so it will be set in OnRunStart.
      if (htp_performance_mode != qnn::HtpPerformanceMode::kHtpDefault) {
        ep->dynamic_htp_performance_mode_ = htp_performance_mode;
        if (htp_performance_mode == qnn::HtpPerformanceMode::kHtpBurst) {
          ep->dynamic_rpc_polling_time_ = 9999;
        } else {
          ep->dynamic_rpc_polling_time_ = 0;
        }
      } else {
        // Reset the dynamic override so a caller can revert to default. OnRunStart
        // prefers dynamic_htp_performance_mode_ over the session default, so without
        // this reset a previously set non-default mode would latch permanently. With
        // it cleared, OnRunStart falls back to the session default perf mode (or
        // applies nothing if that is also default).
        ep->dynamic_htp_performance_mode_ = qnn::HtpPerformanceMode::kHtpDefault;
        ep->dynamic_rpc_polling_time_ = 0;
      }
    } else {
      ORT_CXX_LOG(ep->logger_,
                  ORT_LOGGING_LEVEL_ERROR,
                  ("EP Dynamic Option \"" + key + "\" is not currently supported.").c_str());
      return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Unsupported EP Dynamic Option");
    }
  }  // end for loop

  return nullptr;
}

const char* ORT_API_CALL QnnEp::GetCompiledModelCompatibilityInfoImpl(_In_ OrtEp* this_ptr,
                                                                      _In_ const OrtGraph* /*graph*/) noexcept {
#ifdef USE_QAIRT_API
  if (static_cast<QnnEp*>(this_ptr)->qairt_backend_manager_) {
    return "";
  }
#endif

  QnnEp* ep = static_cast<QnnEp*>(this_ptr);

  Ort::Status status = ep->qnn_cache_compatibility_manager_->SerializeCompatibilityInfo(ep->compatibility_info_,
                                                                                        ep->compatibility_info_string_);
  if (!status.IsOK()) {
    ORT_CXX_LOG(ep->logger_,
                ORT_LOGGING_LEVEL_WARNING,
                ("Failed to serialize compatibility info. " + status.GetErrorMessage()).c_str());
    return "";
  }

  ORT_CXX_LOG(ep->logger_,
              ORT_LOGGING_LEVEL_INFO,
              ("Model compatibility info: " + ep->compatibility_info_string_).c_str());
  return ep->compatibility_info_string_.c_str();
}

OrtStatus* QnnEp::ValidateCompiledModelCompatibilityInfo(const OrtHardwareDevice* const* /*devices*/,
                                                         size_t /*num_devices*/,
                                                         const char* compatibility_info,
                                                         OrtCompiledModelCompatibility* model_compatibility) noexcept {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
    return nullptr;
  }
#endif

  std::string info_string(compatibility_info);
  if (info_string.empty()) {
    ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_WARNING, "No compatibility info to be validated.");
    *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
    return nullptr;
  } else {
    ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_VERBOSE, ("Validating compatibility info: " + info_string).c_str());
  }

#if !defined(__aarch64__) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
  ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_WARNING, "Skip compatibility validation on x86 platforms.");
  *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
  return nullptr;
#endif  // !defined(__aarch64__) && !defined(_M_ARM64) && !defined(_M_ARM64EC)

  qnn::QnnCompatibilityInfo info;
  Ort::Status status = qnn_cache_compatibility_manager_->DeserializeCompatibilityInfo(info_string, info);
  if (!status.IsOK()) {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_WARNING,
                ("Skip compatibility validation due to deserialization failure: " + status.GetErrorMessage()).c_str());
    *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
    return nullptr;
  }

  // Compatibility validation runs before GetCapability. For a normal EPContext
  // session, retain the backend setup used for validation so GetCapability can
  // reuse it. This avoids opening and closing a QNN device solely for
  // validation, only to create the same device again when the cached context
  // is loaded.
  //
  bool is_backend_setup = qnn_backend_manager_->IsBackendSetup();
  // HTP resource sharing creates contexts during SetupBackend and requires
  // graph-derived context_bin_map data, so only the default (0) configuration
  // can reuse the compatibility backend.
  bool compatibility_backend_is_reusable = !options_.htp_share_resource_optimization;
  if (!is_backend_setup) {
    std::unordered_map<std::string, std::unique_ptr<std::vector<std::string>>> dummy_map;
    Ort::Status setup_status = Ort::Status();
    if (compatibility_backend_is_reusable) {
      setup_status = qnn_backend_manager_->SetupBackend(/*load_from_cached_context*/ true,
                                                        /*need_load_system_lib*/ true,
                                                        /*share_ep_contexts*/ false,
                                                        /*htp_share_resource_optimization*/ 0,
                                                        options_.enable_file_mapped_weights,
                                                        rpcmem_library_,
                                                        dummy_map);
    }
    if (!compatibility_backend_is_reusable || !setup_status.IsOK()) {
      // Preserve compatibility validation when the reusable setup is not
      // supported. SetupBackend cleaned up its failed attempt, so retry with
      // the original isolated probe configuration.
      compatibility_backend_is_reusable = false;
      setup_status = qnn_backend_manager_->SetupBackend(true, true, false, 0, false, nullptr, dummy_map);
    }
    if (!setup_status.IsOK()) {
      ORT_CXX_LOG(logger_,
                  ORT_LOGGING_LEVEL_WARNING,
                  ("Skip compatibility validation due to backend setup failure: " +
                   setup_status.GetErrorMessage())
                      .c_str());
      *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
      return nullptr;
    }
    if (compatibility_backend_is_reusable) {
      backend_setup_from_compatibility_check_ = true;
    }
  }

  status = qnn_cache_compatibility_manager_->ValidateCompatibilityInfo(info, *model_compatibility);
  if (!status.IsOK()) {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_WARNING,
                ("Skip compatibility validation due to runtime failure: " + status.GetErrorMessage()).c_str());
    *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
  }

  if (!is_backend_setup && !compatibility_backend_is_reusable) {
    // The isolated compatibility setup is only used for validation.
    qnn_backend_manager_->ReleaseResources();
  }

  return nullptr;
}

OrtStatus* QnnEp::GetHardwareDeviceIncompatibilityDetails(const OrtHardwareDevice* /*hw*/,
                                                          OrtDeviceEpIncompatibilityDetails* details) noexcept {
#ifdef USE_QAIRT_API
  if (qairt_backend_manager_) {
    qnn::QairtBackendManager::SetupFailure failure;
    auto status = qairt_backend_manager_->Setup(&failure);
    OrtDeviceEpIncompatibilityReason reason = OrtDeviceEpIncompatibility_NONE;
    if (!status.IsOK()) {
      if (failure == qnn::QairtBackendManager::SetupFailure::LibraryLoad) {
        reason = OrtDeviceEpIncompatibility_MISSING_DEPENDENCY;
      } else if (failure == qnn::QairtBackendManager::SetupFailure::BackendInitialization) {
        reason = OrtDeviceEpIncompatibility_DRIVER_INCOMPATIBLE;
      } else {
        reason = OrtDeviceEpIncompatibility_UNKNOWN;
      }
    }
    const int32_t error_code = status.IsOK() ? static_cast<int32_t>(ORT_OK)
                                             : static_cast<int32_t>(status.GetErrorCode());
    return ep_api.DeviceEpIncompatibilityDetails_SetDetails(details,
                                                            reason,
                                                            error_code,
                                                            status.IsOK() ? nullptr : status.GetErrorMessage().c_str());
  }
#endif

  // This function is always called by temporary QnnEp, so no need to check if backend is already setup.
  std::unordered_map<std::string, std::unique_ptr<std::vector<std::string>>> dummy_map;
  Ort::Status status = qnn_backend_manager_->SetupBackend(/*load_from_cached_context=*/false,
                                                          /*need_load_system_lib=*/false,
                                                          /*share_ep_contexts=*/false,
                                                          /*htp_share_resource_optimization=*/0,
                                                          /*enable_file_mapped_weights=*/false,
                                                          /*rpcmem_library=*/nullptr,
                                                          dummy_map);

  if (!status.IsOK()) {
    const std::string error_message = status.GetErrorMessage();
    OrtDeviceEpIncompatibilityReason reasons = OrtDeviceEpIncompatibility_UNKNOWN;
    int32_t error_code = QNN_COMMON_ERROR_PLATFORM_NOT_SUPPORTED;

    // Classify the failure based on the error message produced by each SetupBackend step.
    if (error_message.find("Unable to load backend") != std::string::npos ||
        error_message.find("Failed to get QNN providers") != std::string::npos) {
      // LoadBackend: GetQnnInterfaceProvider() failed.
      // The QNN backend shared library (e.g., QnnHtp.dll) or one of its dependencies could
      // not be found or loaded, or the required symbol was not present in the library.
      reasons = OrtDeviceEpIncompatibility_MISSING_DEPENDENCY;
    } else if (error_message.find("Unable to find a valid interface") != std::string::npos) {
      // LoadBackend: GetQnnInterfaceProvider() failed.
      // The library was loaded but no interface version compatible with the required QNN
      // API version was found. The installed QNN driver is too old or too new relative to this build of ORT.
      reasons = OrtDeviceEpIncompatibility_DRIVER_INCOMPATIBLE;
    } else if (error_message.find("Failed to initialize backend") != std::string::npos) {
      // InitializeBackend: QNN backendCreate() failed.
      // The backend library loaded successfully but the driver could not be initialised.
      reasons = OrtDeviceEpIncompatibility_DRIVER_INCOMPATIBLE;
    } else if (error_message.find("Failed to create device") != std::string::npos) {
      // CreateDevice: QNN deviceCreate() failed.
      // The hardware device is not present, not accessible, or not supported by the driver.
      reasons = OrtDeviceEpIncompatibility_DEVICE_INCOMPATIBLE;
    }

    return ep_api.DeviceEpIncompatibilityDetails_SetDetails(
        details,
        reasons,
        error_code,
        error_message.c_str());
  }

  // Since this function is always called by temporary QnnEp, so no need to release resource.

  return ep_api.DeviceEpIncompatibilityDetails_SetDetails(
      details,
      OrtDeviceEpIncompatibility_NONE,
      QNN_SUCCESS,
      nullptr);
}

bool QnnEp::GetHtpPowerConfigId(uint32_t& htp_power_config_id) {
  std::lock_guard<std::mutex> lock(config_id_mutex_);
  if (!htp_power_config_id_.has_value()) {
    return false;
  }

  htp_power_config_id = *htp_power_config_id_;
  return true;
}

void QnnEp::CreateHtpPowerConfigId() const {
  std::lock_guard<std::mutex> lock(config_id_mutex_);
  if (htp_power_config_id_.has_value()) {
    return;
  }

  constexpr uint32_t core_id = 0;
  uint32_t htp_power_config_id;

  Ort::Status rt = qnn_backend_manager_->InitializePowerCfgId(options_.device_id, core_id, htp_power_config_id);

  if (rt.IsOK()) {
    htp_power_config_id_ = htp_power_config_id;
  } else {
    ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_ERROR, "Failed to create HTP power config id.");
  }
}

void QnnEp::WarnIfHnrdPathActive() {
  // Skip checking whether HNRD is active if backend is configured to host mode.
  if (qnn_backend_manager_->IsBackendHostMode()) {
    return;
  }

  if (hnrd_warning_emitted_) {
    return;
  }
  hnrd_warning_emitted_ = true;
  const uint32_t htp_arch = static_cast<uint32_t>(qnn_backend_manager_->GetHtpArch());
  if (htp_arch == static_cast<uint32_t>(QNN_HTP_DEVICE_ARCH_NONE)) {
    return;
  }
  bool hnrd_enabled = false;
  Ort::Status status = qnn::htp_usr_drv::IsHtpUsrDrvEnabled(
      qnn_backend_manager_->GetBackendLibDir(), htp_arch, hnrd_enabled);
  if (!status.IsOK()) {
    ORT_CXX_LOG(logger_,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("HNRD detection skipped: " + status.GetErrorMessage()).c_str());
    return;
  }
  if (!hnrd_enabled) {
    return;
  }
  ORT_CXX_LOG(logger_,
              ORT_LOGGING_LEVEL_WARNING,
              "QNN EP fell back to HTP user-driver (HNRD) path; QNN Stub/Skel libs missing from backend lib dir.");
}

QnnEp::QnnNodeComputeInfo::QnnNodeComputeInfo(QnnEp& ep) : ep(ep) {
  ort_version_supported = ORT_API_VERSION;
  CreateState = CreateStateImpl;
  Compute = ComputeImpl;
  ReleaseState = ReleaseStateImpl;
}

OrtStatus* QnnEp::QnnNodeComputeInfo::CreateStateImpl(OrtNodeComputeInfo* this_ptr,
                                                      OrtNodeComputeContext* compute_context,
                                                      void** compute_state) {
  auto* node_compute_info = static_cast<QnnNodeComputeInfo*>(this_ptr);
  QnnEp& ep = node_compute_info->ep;

  if (ep.options_.prepare_only) {
    ORT_CXX_LOG(ep.logger_, ORT_LOGGING_LEVEL_VERBOSE,
                "Skipping CreateState in enable_htp_prepare_only mode.");
    *compute_state = nullptr;
    return nullptr;
  }

  std::string fused_node_name = ep.ep_api.NodeComputeContext_NodeName(compute_context);
  auto qnn_model_it = ep.qnn_models_.find(fused_node_name);

  // If not found with the fused_node_name, try to find with any available key
  // This handles the case where context models might have different naming
  if (qnn_model_it == ep.qnn_models_.end() && !ep.qnn_models_.empty()) {
    // For context models, there might be only one model, so use the first available
    qnn_model_it = ep.qnn_models_.begin();
  }

  if (qnn_model_it == ep.qnn_models_.end()) {
    std::string message = "Unable to get QnnModel with name " + fused_node_name;
    return ep.ort_api.CreateStatus(ORT_EP_FAIL, message.c_str());
  }

  *compute_state = qnn_model_it->second.get();
  return nullptr;
}

OrtStatus* QnnEp::QnnNodeComputeInfo::ComputeImpl(OrtNodeComputeInfo* this_ptr,
                                                  void* compute_state,
                                                  OrtKernelContext* kernel_context) {
  auto* node_compute_info = static_cast<QnnNodeComputeInfo*>(this_ptr);
  QnnEp& ep = node_compute_info->ep;

  if (ep.options_.prepare_only) {
    return ep.ort_api.CreateStatus(ORT_EP_FAIL,
                                   "QNN EP is in prepare_only mode. Session.Run() is not supported. "
                                   "Load the generated context model for inference.");
  }

  qnn::QnnModel* model = reinterpret_cast<qnn::QnnModel*>(compute_state);
#if QNN_ORT_EP_PROFILING_API_ENABLED
  qnn::QnnEpProfiler* ort_profiler = qnn::QnnEpProfiler::Current();
  RETURN_IF_NOT_OK(model->ExecuteGraph(kernel_context, ep.logger_, *ep.io_dispatch_, ort_profiler));
#else
  RETURN_IF_NOT_OK(model->ExecuteGraph(kernel_context, ep.logger_, *ep.io_dispatch_));
#endif

  return nullptr;
}

void QnnEp::QnnNodeComputeInfo::ReleaseStateImpl(OrtNodeComputeInfo* this_ptr, void* compute_state) {
  // The 'state' is a qnn::QnnModel managed by unique_ptr.
  ORT_UNUSED_PARAMETER(this_ptr);
  ORT_UNUSED_PARAMETER(compute_state);
}

Ort::Status QnnEp::ScopedPerSocQnnBackendSetup::Init(size_t per_soc_idx) {
  if (ep_.options_.share_ep_contexts) {
    RETURN_IF_ERROR(ep_.qnn_backend_manager_->SetActiveSoc(static_cast<int32_t>(per_soc_idx)));
  } else {
    RETURN_IF_ERROR(ep_.qnn_backend_manager_->SetupDevicesAndContexts({ep_.options_.htp_arch_per_soc[per_soc_idx]},
                                                                      {ep_.options_.soc_model_per_soc[per_soc_idx]},
                                                                      /*enable_htp_weight_sharing=*/false,
                                                                      ep_.options_.enable_htp_extended_udma_mode,
                                                                      ep_.options_.prepare_only,
                                                                      ep_.enable_htp_ref_weight_sharing_,
                                                                      ep_.options_.enable_htp_graph_splitting,
                                                                      ep_.options_.htp_graph_splitting_num_prepare_threads));
    RETURN_IF_ERROR(ep_.qnn_backend_manager_->SetActiveSoc(0));

    if (qnn::IsNpuBackend(ep_.qnn_backend_manager_->GetQnnBackendType())) {
      ep_.CreateHtpPowerConfigId();
    }
  }

  return Ort::Status();
}

QnnEp::ScopedPerSocQnnBackendSetup::~ScopedPerSocQnnBackendSetup() {
  if (ep_.options_.share_ep_contexts) {
    if (Ort::Status status = ep_.qnn_backend_manager_->SetActiveSoc(-1); !status.IsOK()) {
      ORT_CXX_LOG(ep_.logger_,
                  ORT_LOGGING_LEVEL_ERROR,
                  ("Failed to reset active SoC. Error: " + status.GetErrorMessage()).c_str());
    }
  } else {
    if (qnn::IsNpuBackend(ep_.qnn_backend_manager_->GetQnnBackendType()) && ep_.htp_power_config_id_.has_value()) {
      ep_.qnn_backend_manager_->DropBoostedPowerConfigId(*ep_.htp_power_config_id_);
      ep_.qnn_backend_manager_->DestroyHtpPowerConfigId(*ep_.htp_power_config_id_);
      ep_.htp_power_config_id_.reset();
    }
    ep_.qnn_backend_manager_->ReleaseDeviceAndContext();
  }
}

}  // namespace onnxruntime
