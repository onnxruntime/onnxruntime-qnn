// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License

#pragma once

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "HTP/QnnHtpGraph.h"

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/op_package/op_package.h"
#include "core/providers/qnn/genie/genie_api_loader.h"

namespace onnxruntime {

// Every session option the QNN EP reads, parsed once at QnnEp construction by ParseQnnEpOptions().
// QnnEp reads this struct instead of the session options. Fields marked [EP-mut] may still be
// overwritten by QnnEp after parsing (e.g. a dump directory that is not writable disables the dump).
struct QnnEpOptions {
  // === ORT-defined session options ===
  bool disable_cpu_ep_fallback = false;  // kOrtSessionOptionsDisableCPUEPFallback
  bool context_cache_enabled = false;    // kOrtSessionOptionEpContextEnable
  bool context_embed_mode = true;        // kOrtSessionOptionEpContextEmbedMode
  std::string context_cache_path;        // kOrtSessionOptionEpContextFilePath
  std::string context_node_name_prefix;  // kOrtSessionOptionEpContextNodeNamePrefix
  bool share_ep_contexts = false;        // kOrtSessionOptionShareEpContexts
  bool stop_share_ep_contexts = false;   // kOrtSessionOptionStopShareEpContexts

  // === Workflow ===
  bool prepare_only = false;  // enable_htp_prepare_only. Forced to true for multi-SoC EP context.
  bool prepare_and_load = false;

  // === QnnBackendManagerConfig inputs ===
  std::string backend_path;  // backend_type | backend_path
  qnn::ProfilingLevel profiling_level = qnn::ProfilingLevel::OFF;
  std::string profiling_file_path;
  qnn::ContextPriority context_priority = qnn::ContextPriority::NORMAL;
  std::string qnn_saver_path;  // When non-empty, the QNN IR options below are not read.
  bool dump_qnn_ir_dlc = false;
  std::string dump_qnn_ir_dlc_dir;
  std::string qnn_ir_backend_path;
  uint32_t device_id = 0;
  QnnHtpDevice_Arch_t htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
  uint32_t soc_model = QNN_SOC_MODEL_UNKNOWN;
  std::vector<qnn::OpPackage> op_packages;
  bool skip_qnn_version_check = false;
  bool skip_backend_op_validation = false;
  uint64_t htp_reused_io_limit_mb = 0;
  bool enable_htp_cross_device_prepare = false;
  bool htp_context_init_acceleration = false;

  // === Multi-SoC context binary (a.k.a. Flexible Context Binary) ===
  // Enabled when soc_model or htp_arch is a comma-separated list. The per-SoC vectors have equal size.
  bool enable_multi_soc_ep_context = false;
  std::vector<QnnHtpDevice_Arch_t> htp_arch_per_soc;
  std::vector<uint32_t> soc_model_per_soc;
  std::vector<qnn::HtpGraphConfigs_t> htp_graph_configs_per_soc;

  // === Graph / model settings consumed downstream ===
  qnn::HtpGraphConfigs_t htp_graph_configs;
  // .htp_shared_memory is enable_htp_shared_memory_allocator.
  // .op_affinity is loaded from the op_affinity config file. [EP-mut: seeded in GetCapability]
  qnn::ModelSettings model_settings = {};

  // === HTP performance ===
  qnn::HtpPerformanceMode htp_performance_mode = qnn::HtpPerformanceMode::kHtpDefault;
  uint32_t rpc_control_latency = 0;
  uint32_t rpc_polling_time = 0;  // 9999 when htp_performance_mode is burst.

  // === HTP misc ===
  uint8_t htp_share_resource_optimization = 0;  // htp_share_resource_optimization | enable_vtcm_backup_buffer_sharing
  bool enable_file_mapped_weights = true;       // !disable_file_mapped_weights [EP-mut: RPCMEM load failure]
  bool enable_spill_fill_buffer = false;
  bool enable_htp_extended_udma_mode = false;
  // HTP Graph Splitting (Graph Program Executor). Requires QAIRT SDK 2.49+ at runtime.
  bool enable_htp_graph_splitting = false;
  // Number of threads to prepare split subgraphs in parallel. UINT32_MAX = auto-select.
  // Only meaningful when enable_htp_graph_splitting is true. Requires QAIRT SDK 2.51+.
  uint32_t htp_graph_splitting_num_prepare_threads = UINT32_MAX;
  uint8_t num_graph_prepare_threads = 8;  // Only used on Windows ARM64.
  bool enable_dx12_shared_memory_allocator = false;

  // === Debug / dump ===
  bool dump_json_qnn_graph = false;  // [EP-mut: directory probe]
  std::string json_qnn_graph_dir;
  bool enable_framework_op_trace = false;  // [EP-mut: directory probe]
  std::string framework_op_trace_dir;      // [EP-mut: defaults to the current directory]
  // Dumps the ONNX graph the EP receives in GetCapabilityImpl (compile-time, pre-partition)
  // as a QNN-Netron-schema JSON. Distinct from dump_json_qnn_graph, which dumps the post-compile QNN graph.
  bool dump_qnn_ep_input_graph = false;      // [EP-mut: directory probe]
  std::string dump_qnn_ep_input_graph_dir;   // Read only when dump_qnn_ep_input_graph is set.
                                             // [EP-mut: defaults to the current directory]

  // === Genie ===
  GenieLog_Level_t genie_log_level = GENIE_LOG_LEVEL_ERROR;
};

// Every run option the QNN EP reads, parsed in OnRunStart.
struct QnnEpRunOptions {
  qnn::HtpPerformanceMode pre_run_perf_mode = qnn::HtpPerformanceMode::kHtpDefault;   // kOrtRunOptionsConfigQnnPerfMode
  qnn::HtpPerformanceMode post_run_perf_mode = qnn::HtpPerformanceMode::kHtpDefault;  // ...QnnPerfModePostRun
  uint32_t rpc_control_latency = 0;  // kOrtRunOptionsConfigQnnRpcControlLatency, falls back to the session value.
  const char* lora_config = nullptr;  // kOrtRunOptionsConfigQnnLoraConfig. Points into the OrtRunOptions.
};

// Parses all QNN EP session options in three stages:
//   1. parse:  read each option and convert it to a value.
//   2. adjust: derive values from other options or from build gates (e.g. SDK version).
//   3. check:  validate combinations of options.
// Throws std::runtime_error on an invalid option or combination.
QnnEpOptions ParseQnnEpOptions(const OrtApi& ort_api,
                               const OrtSessionOptions& session_options,
                               const std::string& ep_name,
                               const Ort::Logger& logger);

// Parses all QNN EP run options. rpc_control_latency falls back to session_rpc_control_latency when unset or invalid.
QnnEpRunOptions ParseQnnEpRunOptions(const OrtApi& ort_api,
                                     const OrtRunOptions* run_options,
                                     uint32_t session_rpc_control_latency,
                                     const Ort::Logger& logger);

// Shared with QnnEp, which still parses dynamic options and needs the Genie backend path.
extern const std::string kDefaultGenieBackendPath;

void ParseHtpPerformanceMode(std::string htp_performance_mode_string,
                             qnn::HtpPerformanceMode& htp_performance_mode,
                             const Ort::Logger& logger);

// Strictly parses an integer without throwing or modifying `out` on failure.
// std::from_chars rejects leading whitespace and reports overflow for the target type.
template <typename T>
bool TryParseInteger(std::string_view value, T& out) {
  // All current option values are non-negative, so reject explicit signs consistently for signed and unsigned T.
  if (value.empty() || value.front() == '+' || value.front() == '-') {
    return false;
  }

  T parsed{};
  const char* begin = value.data();
  const char* end = begin + value.size();
  auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }

  out = parsed;
  return true;
}

}  // namespace onnxruntime
