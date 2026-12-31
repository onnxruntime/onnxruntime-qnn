// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "HTP/QnnHtpGraph.h"

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/op_package/op_package.h"
#include "core/providers/qnn/genie/genie_api_loader.h"

namespace onnxruntime {
namespace qnn {

namespace option_keys {
inline constexpr char kBackendPath[] = "backend_path";
inline constexpr char kBackendType[] = "backend_type";
inline constexpr char kDeviceId[] = "device_id";
inline constexpr char kDisableFileMappedWeights[] = "disable_file_mapped_weights";
inline constexpr char kDisableHtpAdvancedActivationFusion[] = "disable_htp_advanced_activation_fusion";
inline constexpr char kDumpJsonQnnGraph[] = "dump_json_qnn_graph";
inline constexpr char kDumpQnnEpInputGraph[] = "dump_qnn_ep_input_graph";
inline constexpr char kDumpQnnEpInputGraphDir[] = "dump_qnn_ep_input_graph_dir";
inline constexpr char kDumpQnnIrDlc[] = "dump_qnn_ir_dlc";
inline constexpr char kDumpQnnIrDlcDir[] = "dump_qnn_ir_dlc_dir";
inline constexpr char kEnableBlockQuantWeightOptimization[] = "enable_block_quant_weight_optimization";
inline constexpr char kEnableDx12SharedMemoryAllocator[] = "enable_dx12_shared_memory_allocator";
inline constexpr char kEnableFrameworkOpTrace[] = "enable_framework_op_trace";
inline constexpr char kEnableHtpCrossDevicePrepare[] = "enable_htp_cross_device_prepare";
inline constexpr char kEnableHtpFp16ClampOverflow[] = "enable_htp_fp16_clamp_overflow";
inline constexpr char kEnableHtpFp16Precision[] = "enable_htp_fp16_precision";
inline constexpr char kEnableHtpGraphSplitting[] = "enable_htp_graph_splitting";
inline constexpr char kEnableHtpMatmulLut[] = "enable_htp_matmul_lut";
inline constexpr char kEnableHtpMonolithicLstm[] = "enable_htp_monolithic_lstm";
inline constexpr char kEnableHtpPredication[] = "enable_htp_predication";
inline constexpr char kEnableHtpPrepareAndLoad[] = "enable_htp_prepare_and_load";
inline constexpr char kEnableHtpPrepareOnly[] = "enable_htp_prepare_only";
inline constexpr char kEnableHtpSharedMemoryAllocator[] = "enable_htp_shared_memory_allocator";
inline constexpr char kEnableHtpSpillFillBuffer[] = "enable_htp_spill_fill_buffer";
inline constexpr char kEnableVtcmBackupBufferSharing[] = "enable_vtcm_backup_buffer_sharing";
inline constexpr char kExtendedUdma[] = "extended_udma";
inline constexpr char kForceSymmetricUint16OnMatmul[] = "force_symmetric_uint16_on_matmul";
inline constexpr char kFrameworkOpTraceDir[] = "framework_op_trace_dir";
inline constexpr char kGenieLogLevel[] = "genie_log_level";
inline constexpr char kHtpArch[] = "htp_arch";
inline constexpr char kHtpBf16Enable[] = "htp_bf16_enable";
inline constexpr char kHtpContextInitAcceleration[] = "htp_context_init_acceleration";
inline constexpr char kHtpGraphFinalizationOptimizationMode[] = "htp_graph_finalization_optimization_mode";
inline constexpr char kHtpGraphSplittingNumPrepareThreads[] = "htp_graph_splitting_num_prepare_threads";
inline constexpr char kHtpNumCores[] = "htp_num_cores";
inline constexpr char kHtpPerformanceMode[] = "htp_performance_mode";
inline constexpr char kHtpReusedIoLimitMb[] = "htp_reused_io_limit_mb";
inline constexpr char kHtpShareResourceOptimization[] = "htp_share_resource_optimization";
inline constexpr char kJsonQnnGraphDir[] = "json_qnn_graph_dir";
inline constexpr char kNumGraphPrepareThreads[] = "num_graph_prepare_threads";
inline constexpr char kOffloadGraphIoQuantization[] = "offload_graph_io_quantization";
inline constexpr char kOpAffinity[] = "op_affinity";
inline constexpr char kOpPackages[] = "op_packages";
inline constexpr char kProfilingFilePath[] = "profiling_file_path";
inline constexpr char kProfilingLevel[] = "profiling_level";
inline constexpr char kQnnContextPriority[] = "qnn_context_priority";
inline constexpr char kQnnIrBackendPath[] = "qnn_ir_backend_path";
inline constexpr char kQnnSaverPath[] = "qnn_saver_path";
inline constexpr char kRpcControlLatency[] = "rpc_control_latency";
inline constexpr char kSkipBackendOpValidation[] = "skip_backend_op_validation";
inline constexpr char kSkipQnnVersionCheck[] = "skip_qnn_version_check";
inline constexpr char kSocModel[] = "soc_model";
inline constexpr char kUseNativeMatmul[] = "use_native_matmul";
inline constexpr char kVtcmMb[] = "vtcm_mb";
}  // namespace option_keys

// Every session option the QNN EP reads, parsed once at QnnEp construction by ParseQnnEpOptions().
// QnnEp reads this struct instead of the session options. Fields marked [EP-mut] may still be
// overwritten by QnnEp after parsing (e.g. a dump directory that is not writable disables the dump).
struct QnnEpOptions {
  // === ORT-defined session options ===
  bool disable_cpu_ep_fallback = false;  // kOrtSessionOptionsDisableCPUEPFallback
  bool context_cache_enabled = false;    // kOrtSessionOptionEpContextEnable
  bool context_embed_mode = false;       // kOrtSessionOptionEpContextEmbedMode
  std::string context_cache_path;        // kOrtSessionOptionEpContextFilePath
  std::string context_node_name_prefix;  // kOrtSessionOptionEpContextNodeNamePrefix
  bool share_ep_contexts = false;        // kOrtSessionOptionShareEpContexts
  bool stop_share_ep_contexts = false;   // kOrtSessionOptionStopShareEpContexts

  // === Workflow ===
  bool prepare_only = false;  // enable_htp_prepare_only. Forced to true for multi-SoC EP context.
  bool prepare_and_load = false;

  // === QnnBackendManagerConfig inputs ===
  std::string backend_path;  // backend_type | backend_path
  ProfilingLevel profiling_level = ProfilingLevel::OFF;
  std::string profiling_file_path;
  ContextPriority context_priority = ContextPriority::NORMAL;
  std::string qnn_saver_path;  // When non-empty, the QNN IR options below are not read.
  bool dump_qnn_ir_dlc = false;
  std::string dump_qnn_ir_dlc_dir;
  std::string qnn_ir_backend_path;
  uint32_t device_id = 0;
  QnnHtpDevice_Arch_t htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
  uint32_t soc_model = QNN_SOC_MODEL_UNKNOWN;
  std::vector<OpPackage> op_packages;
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
  std::vector<HtpGraphConfigs_t> htp_graph_configs_per_soc;

  // === Graph / model settings consumed downstream ===
  HtpGraphConfigs_t htp_graph_configs;
  // .htp_shared_memory is enable_htp_shared_memory_allocator.
  // .op_affinity is loaded from the op_affinity config file. [EP-mut: seeded in GetCapability]
  ModelSettings model_settings = {};

  // === HTP performance ===
  HtpPerformanceMode htp_performance_mode = HtpPerformanceMode::kHtpDefault;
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
  bool dump_qnn_ep_input_graph = false;     // [EP-mut: directory probe]
  std::string dump_qnn_ep_input_graph_dir;  // Read only when dump_qnn_ep_input_graph is set.
                                            // [EP-mut: defaults to the current directory]

  // === Genie ===
  GenieLog_Level_t genie_log_level = GENIE_LOG_LEVEL_ERROR;
};

// Every run option the QNN EP reads, parsed in OnRunStart.
struct QnnEpRunOptions {
  HtpPerformanceMode pre_run_perf_mode = HtpPerformanceMode::kHtpDefault;   // kOrtRunOptionsConfigQnnPerfMode
  HtpPerformanceMode post_run_perf_mode = HtpPerformanceMode::kHtpDefault;  // ...QnnPerfModePostRun
  uint32_t rpc_control_latency = 0;                                         // kOrtRunOptionsConfigQnnRpcControlLatency,
                                                                            // falls back to the session value.
  const char* lora_config = nullptr;                                        // kOrtRunOptionsConfigQnnLoraConfig.
                                                                            // Points into the OrtRunOptions.
};

}  // namespace qnn
}  // namespace onnxruntime
