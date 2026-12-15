// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Helpers shared by session / run option parsing and QnnEp.

#pragma once

#include <charconv>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_def.h"

namespace onnxruntime {
namespace qnn {

inline std::string MakeSharedLibraryPath(std::string_view name) {
#if defined(_WIN32)
  return std::string(name) + ".dll";
#else
  return "lib" + std::string(name) + ".so";
#endif
}

// Default backend library file names. Used by backend_type / backend_path parsing and by QnnEp
// (e.g. the Genie pathway always loads kDefaultGenieBackendPath).
inline const std::string kDefaultCpuBackendPath = MakeSharedLibraryPath("QnnCpu");
inline const std::string kDefaultGenieBackendPath = MakeSharedLibraryPath("Genie");
inline const std::string kDefaultGpuBackendPath = MakeSharedLibraryPath("QnnGpu");
inline const std::string kDefaultHtpBackendPath = MakeSharedLibraryPath("QnnHtp");
inline const std::string kDefaultSaverBackendPath = MakeSharedLibraryPath("QnnSaver");
inline const std::string kDefaultIrBackendPath = MakeSharedLibraryPath("QnnIr");

// Best-effort mapping from a resolved backend library path to the QnnBackendType it will load.
// Both the 'backend_type' and 'backend_path' provider options funnel into a single backend_path
// string (ParseBackendTypeName turns the former into the latter).
std::optional<QnnBackendType> InferBackendTypeFromPath(const std::string& backend_path);

// Returns the provider option key for `key`, i.e. GetProviderOptionPrefix(ep_name) + key.
std::string FormatEPConfigKey(const std::string& ep_name, const std::string& key);

void ParseHtpPerformanceMode(std::string htp_performance_mode_string,
                             HtpPerformanceMode& htp_performance_mode,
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

}  // namespace qnn
}  // namespace onnxruntime
