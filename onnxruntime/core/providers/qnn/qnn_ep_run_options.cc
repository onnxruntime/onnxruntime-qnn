// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License

// Parsing of QNN EP run options. See QnnEpRunOptions and ParseQnnEpRunOptions() in qnn_ep_options.h.

#include "core/providers/qnn/qnn_ep_options.h"

#include <string>

namespace onnxruntime {

QnnEpRunOptions ParseQnnEpRunOptions(const OrtApi& ort_api,
                                     const OrtRunOptions* run_options,
                                     uint32_t session_rpc_control_latency,
                                     const Ort::Logger& logger) {
  QnnEpRunOptions options;

  const char* htp_perf_mode = nullptr;
  htp_perf_mode = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnPerfMode);
  if (htp_perf_mode != nullptr) {
    ParseHtpPerformanceMode(htp_perf_mode, options.pre_run_perf_mode, logger);
  }

  htp_perf_mode = nullptr;
  htp_perf_mode = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnPerfModePostRun);
  if (htp_perf_mode != nullptr) {
    ParseHtpPerformanceMode(htp_perf_mode, options.post_run_perf_mode, logger);
  }

  const char* rpc_latency = nullptr;
  rpc_latency = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnRpcControlLatency);
  uint32_t rpc_control_latency = 0;
  if (rpc_latency != nullptr) {
    if (TryParseInteger(rpc_latency, rpc_control_latency)) {
      options.rpc_control_latency = rpc_control_latency;

      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (std::string("rpc_control_latency: ") + rpc_latency).c_str());
    } else {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                  (std::string("Invalid rpc_control_latency: '") + rpc_latency + "'. Ignoring.").c_str());
      options.rpc_control_latency = session_rpc_control_latency;
    }
  } else {
    options.rpc_control_latency = session_rpc_control_latency;
  }

  options.lora_config = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnLoraConfig);
  if (options.lora_config != nullptr) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (std::string("lora_config: ") + options.lora_config).c_str());
  }

  return options;
}

}  // namespace onnxruntime
