// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Parsing of QNN EP run options. See QnnEpRunOptions in qnn_ep_options.h and ParseQnnEpRunOptions() in
// qnn_ep_run_options.h.

#include "core/providers/qnn/ep_options/qnn_ep_run_options.h"

#include <string>

#include "core/providers/qnn/ep_options/qnn_ep_options_utils.h"

namespace onnxruntime {
namespace qnn {

QnnEpRunOptions ParseQnnEpRunOptions(const OrtApi& ort_api,
                                     const OrtRunOptions* run_options,
                                     const QnnEpOptions& ep_options,
                                     const Ort::Logger& logger) {
  QnnEpRunOptions options;

  // qnn.htp_perf_mode
  const char* htp_perf_mode = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnPerfMode);
  if (htp_perf_mode != nullptr) {
    ParseHtpPerformanceMode(htp_perf_mode, options.pre_run_perf_mode, logger);
  }

  // qnn.htp_perf_mode_post_run
  htp_perf_mode = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnPerfModePostRun);
  if (htp_perf_mode != nullptr) {
    ParseHtpPerformanceMode(htp_perf_mode, options.post_run_perf_mode, logger);
  }

  // qnn.rpc_control_latency
  const char* rpc_latency = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnRpcControlLatency);
  uint32_t rpc_control_latency = 0;
  if (rpc_latency != nullptr) {
    if (TryParseInteger(rpc_latency, rpc_control_latency)) {
      options.rpc_control_latency = rpc_control_latency;

      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (std::string("rpc_control_latency: ") + rpc_latency).c_str());
    } else {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                  (std::string("Invalid rpc_control_latency: '") + rpc_latency + "'. Ignoring.").c_str());
      options.rpc_control_latency = ep_options.rpc_control_latency;
    }
  } else {
    options.rpc_control_latency = ep_options.rpc_control_latency;
  }

  // qnn.lora_config
  options.lora_config = ort_api.GetRunConfigEntry(run_options, kOrtRunOptionsConfigQnnLoraConfig);
  if (options.lora_config != nullptr) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (std::string("lora_config: ") + options.lora_config).c_str());
  }

  return options;
}

}  // namespace qnn
}  // namespace onnxruntime
