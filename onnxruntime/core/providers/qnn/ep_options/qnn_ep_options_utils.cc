// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/ep_options/qnn_ep_options_utils.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <optional>
#include <string>

namespace onnxruntime {
namespace qnn {

std::optional<QnnBackendType> InferBackendTypeFromPath(const std::string& backend_path) {
  const std::string filename = std::filesystem::path(backend_path).filename().string();

#ifdef USE_QAIRT_API
  if (filename == MakeSharedLibraryPath("QairtCpu")) {
    return QnnBackendType::CPU;
  }
  if (filename == MakeSharedLibraryPath("QairtGpu")) {
    return QnnBackendType::GPU;
  }
  if (filename == MakeSharedLibraryPath("QairtHtp")) {
    return QnnBackendType::HTP;
  }
#endif
  if (filename == kDefaultCpuBackendPath) {
    return QnnBackendType::CPU;
  }
  if (filename == kDefaultGpuBackendPath) {
    return QnnBackendType::GPU;
  }
  if (filename == kDefaultHtpBackendPath) {
    return QnnBackendType::HTP;
  }
  return std::nullopt;
}

std::string FormatEPConfigKey(const std::string& ep_name, const std::string& key) {
  return GetProviderOptionPrefix(ep_name) + key;
}

void ParseHtpPerformanceMode(std::string htp_performance_mode_string,
                             HtpPerformanceMode& htp_performance_mode,
                             const Ort::Logger& logger) {
  std::transform(htp_performance_mode_string.begin(), htp_performance_mode_string.end(),
                 htp_performance_mode_string.begin(), [](unsigned char c) { return std::tolower(c); });
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Htp performance mode: " + htp_performance_mode_string).c_str());
  if (htp_performance_mode_string == "burst") {
    htp_performance_mode = HtpPerformanceMode::kHtpBurst;
  } else if (htp_performance_mode_string == "balanced") {
    htp_performance_mode = HtpPerformanceMode::kHtpBalanced;
  } else if (htp_performance_mode_string == "default") {
    htp_performance_mode = HtpPerformanceMode::kHtpDefault;
  } else if (htp_performance_mode_string == "high_performance") {
    htp_performance_mode = HtpPerformanceMode::kHtpHighPerformance;
  } else if (htp_performance_mode_string == "high_power_saver") {
    htp_performance_mode = HtpPerformanceMode::kHtpHighPowerSaver;
  } else if (htp_performance_mode_string == "low_balanced") {
    htp_performance_mode = HtpPerformanceMode::kHtpLowBalanced;
  } else if (htp_performance_mode_string == "low_power_saver") {
    htp_performance_mode = HtpPerformanceMode::kHtpLowPowerSaver;
  } else if (htp_performance_mode_string == "power_saver") {
    htp_performance_mode = HtpPerformanceMode::kHtpPowerSaver;
  } else if (htp_performance_mode_string == "extreme_power_saver") {
    htp_performance_mode = HtpPerformanceMode::kHtpExtremePowerSaver;
  } else if (htp_performance_mode_string == "sustained_high_performance") {
    htp_performance_mode = HtpPerformanceMode::kHtpSustainedHighPerformance;
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "Htp performance mode not valid.");
  }
}

}  // namespace qnn
}  // namespace onnxruntime
