// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License

// Parsing of QNN EP session options. See QnnEpOptions and ParseQnnEpOptions() in qnn_ep_options.h.

#include "core/providers/qnn/qnn_ep_options.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// Defines the QNN_*_AVAILABLE build gates tested by the adjust stage below.
#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/op_package/op_package_parser.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/op_affinity/qnn_op_affinity_map.h"
#include "core/providers/qnn/soc_utility/soc_utils.h"

namespace onnxruntime {

static std::string MakeSharedLibraryPath(std::string_view name) {
#if defined(_WIN32)
  return std::string(name) + ".dll";
#else
  return "lib" + std::string(name) + ".so";
#endif
}

const std::string kDefaultCpuBackendPath = MakeSharedLibraryPath("QnnCpu");
const std::string kDefaultGenieBackendPath = MakeSharedLibraryPath("Genie");
const std::string kDefaultGpuBackendPath = MakeSharedLibraryPath("QnnGpu");
const std::string kDefaultHtpBackendPath = MakeSharedLibraryPath("QnnHtp");
const std::string kDefaultSaverBackendPath = MakeSharedLibraryPath("QnnSaver");
const std::string kDefaultIrBackendPath = MakeSharedLibraryPath("QnnIr");

// File-scope (unlike the other backend type name constants defined inside ParseBackendTypeName)
// because kGenieBackendTypeName is also referenced from other call sites in this file.
constexpr std::string_view kGenieBackendTypeName{"genie"};

constexpr const char* kQnnOpAffinityKey = "op_affinity";

// Best-effort mapping from a resolved backend library path to the QnnBackendType it will load.
// Both the 'backend_type' and 'backend_path' provider options funnel into a single backend_path
// string (ParseBackendTypeName turns the former into the latter).
static std::optional<qnn::QnnBackendType> InferBackendTypeFromPath(const std::string& backend_path) {
  const std::string filename = std::filesystem::path(backend_path).filename().string();

  if (filename == kDefaultCpuBackendPath) {
    return qnn::QnnBackendType::CPU;
  }
  if (filename == kDefaultGpuBackendPath) {
    return qnn::QnnBackendType::GPU;
  }
  if (filename == kDefaultHtpBackendPath) {
    return qnn::QnnBackendType::HTP;
  }
  return std::nullopt;
}

static bool ParseBackendTypeName(std::string_view backend_type_name,
                                 std::string& backend_path,
                                 const Ort::Logger& logger) {
  constexpr std::string_view kCpuBackendTypeName{"cpu"};
  constexpr std::string_view kGpuBackendTypeName{"gpu"};
  constexpr std::string_view kHtpBackendTypeName{"htp"};
  constexpr std::string_view kSaverBackendTypeName{"saver"};
  constexpr std::string_view kIrBackendTypeName{"ir"};

  constexpr std::array kAllowedBackendTypeNames{
      kCpuBackendTypeName,
      kGenieBackendTypeName,
      kGpuBackendTypeName,
      kHtpBackendTypeName,
      kSaverBackendTypeName,
      kIrBackendTypeName,
  };

  std::optional<std::string> associated_backend_path{};
  if (backend_type_name == kCpuBackendTypeName) {
    associated_backend_path = kDefaultCpuBackendPath;
  } else if (backend_type_name == kGenieBackendTypeName) {
    associated_backend_path = kDefaultGenieBackendPath;
  } else if (backend_type_name == kGpuBackendTypeName) {
    associated_backend_path = kDefaultGpuBackendPath;
  } else if (backend_type_name == kHtpBackendTypeName) {
    associated_backend_path = kDefaultHtpBackendPath;
  } else if (backend_type_name == kSaverBackendTypeName) {
    associated_backend_path = kDefaultSaverBackendPath;
  } else if (backend_type_name == kIrBackendTypeName) {
    associated_backend_path = kDefaultIrBackendPath;
  }

  if (associated_backend_path.has_value()) {
    backend_path = std::move(*associated_backend_path);
    return true;
  }

  std::ostringstream warning{};
  warning << "Invalid backend type name: " << backend_type_name << ". Allowed backend type names: ";
  for (size_t i = 0; i < kAllowedBackendTypeNames.size(); ++i) {
    warning << kAllowedBackendTypeNames[i];
    if (i + 1 < kAllowedBackendTypeNames.size()) {
      warning << ", ";
    }
  }
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, warning.str().c_str());
  return false;
}

static GenieLog_Level_t ResolveGenieLogLevel(std::string_view lvl) {
  if (lvl == "warn") return GENIE_LOG_LEVEL_WARN;
  if (lvl == "verbose") return GENIE_LOG_LEVEL_VERBOSE;
  if (lvl == "info") return GENIE_LOG_LEVEL_INFO;
  return GENIE_LOG_LEVEL_ERROR;
}

static void ParseProfilingLevel(std::string profiling_level_string,
                                qnn::ProfilingLevel& profiling_level,
                                const Ort::Logger& logger) {
  std::transform(profiling_level_string.begin(), profiling_level_string.end(),
                 profiling_level_string.begin(), [](unsigned char c) { return std::tolower(c); });
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_INFO, ("profiling_level: " + profiling_level_string).c_str());
  if (profiling_level_string == "off") {
    profiling_level = qnn::ProfilingLevel::OFF;
  } else if (profiling_level_string == "basic") {
    profiling_level = qnn::ProfilingLevel::BASIC;
  } else if (profiling_level_string == "detailed") {
    profiling_level = qnn::ProfilingLevel::DETAILED;
  } else if (profiling_level_string == "optrace") {
    profiling_level = qnn::ProfilingLevel::OPTRACE;
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "Profiling level not valid.");
  }
}

void ParseHtpPerformanceMode(std::string htp_performance_mode_string,
                             qnn::HtpPerformanceMode& htp_performance_mode,
                             const Ort::Logger& logger) {
  std::transform(htp_performance_mode_string.begin(), htp_performance_mode_string.end(),
                 htp_performance_mode_string.begin(), [](unsigned char c) { return std::tolower(c); });
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Htp performance mode: " + htp_performance_mode_string).c_str());
  if (htp_performance_mode_string == "burst") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpBurst;
  } else if (htp_performance_mode_string == "balanced") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpBalanced;
  } else if (htp_performance_mode_string == "default") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpDefault;
  } else if (htp_performance_mode_string == "high_performance") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpHighPerformance;
  } else if (htp_performance_mode_string == "high_power_saver") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpHighPowerSaver;
  } else if (htp_performance_mode_string == "low_balanced") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpLowBalanced;
  } else if (htp_performance_mode_string == "low_power_saver") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpLowPowerSaver;
  } else if (htp_performance_mode_string == "power_saver") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpPowerSaver;
  } else if (htp_performance_mode_string == "extreme_power_saver") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpExtremePowerSaver;
  } else if (htp_performance_mode_string == "sustained_high_performance") {
    htp_performance_mode = qnn::HtpPerformanceMode::kHtpSustainedHighPerformance;
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "Htp performance mode not valid.");
  }
}

static void ParseQnnContextPriority(std::string context_priority_string,
                                    qnn::ContextPriority& context_priority,
                                    const Ort::Logger& logger) {
  std::transform(context_priority_string.begin(), context_priority_string.end(),
                 context_priority_string.begin(), [](unsigned char c) { return std::tolower(c); });
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("QNN context priority: " + context_priority_string).c_str());
  if (context_priority_string == "low") {
    context_priority = qnn::ContextPriority::LOW;
  } else if (context_priority_string == "normal_low") {
    context_priority = qnn::ContextPriority::NORMAL_LOW;
  } else if (context_priority_string == "normal") {
    context_priority = qnn::ContextPriority::NORMAL;
  } else if (context_priority_string == "normal_high") {
    context_priority = qnn::ContextPriority::NORMAL_HIGH;
  } else if (context_priority_string == "high") {
    context_priority = qnn::ContextPriority::HIGH;
  } else if (context_priority_string == "high_plus") {
    context_priority = qnn::ContextPriority::HIGH_PLUS;
  } else if (context_priority_string == "critical") {
    context_priority = qnn::ContextPriority::CRITICAL;
  } else if (context_priority_string == "critical_plus") {
    context_priority = qnn::ContextPriority::CRITICAL_PLUS;
  } else {
    context_priority = qnn::ContextPriority::UNDEFINED;
    std::string msg = "QNN context priority: " + context_priority_string + " not valid, set to undefined.";
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, msg.c_str());
  }
}

static void ParseHtpGraphFinalizationOptimizationMode(
    const std::string& htp_graph_finalization_opt_mode_string,
    qnn::HtpGraphFinalizationOptimizationMode& htp_graph_finalization_opt_mode,
    const Ort::Logger& logger) {
  ORT_CXX_LOG(logger,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("HTP graph finalization optimization mode: " + htp_graph_finalization_opt_mode_string).c_str());

  if (htp_graph_finalization_opt_mode_string.empty() || htp_graph_finalization_opt_mode_string == "0") {
    htp_graph_finalization_opt_mode = qnn::HtpGraphFinalizationOptimizationMode::kDefault;
  } else if (htp_graph_finalization_opt_mode_string == "1") {
    htp_graph_finalization_opt_mode = qnn::HtpGraphFinalizationOptimizationMode::kMode1;
  } else if (htp_graph_finalization_opt_mode_string == "2") {
    htp_graph_finalization_opt_mode = qnn::HtpGraphFinalizationOptimizationMode::kMode2;
  } else if (htp_graph_finalization_opt_mode_string == "3") {
    htp_graph_finalization_opt_mode = qnn::HtpGraphFinalizationOptimizationMode::kMode3;
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING,
                ("Invalid HTP graph finalization optimization mode: " + htp_graph_finalization_opt_mode_string).c_str());
  }
}

static void ParseVtcmSize(const std::string& vtcm_size_in_mb_string,
                          int32_t& vtcm_size_in_mb,
                          const Ort::Logger& logger) {
  int32_t parsed = 0;
  if (!TryParseInteger(vtcm_size_in_mb_string, parsed) || parsed <= 0) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING,
                ("Invalid vtcm_mb: " + vtcm_size_in_mb_string + " will be skipped").c_str());
    return;
  }
  vtcm_size_in_mb = parsed;
}

static void ParseHtpArchitecture(const std::string& htp_arch_string,
                                 QnnHtpDevice_Arch_t& qnn_htp_arch,
                                 const Ort::Logger& logger) {
  if (const auto architecture = qnn::soc::ParseHtpArchitecture(htp_arch_string)) {
    qnn_htp_arch = static_cast<QnnHtpDevice_Arch_t>(*architecture);
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, ("Invalid HTP architecture: " + htp_arch_string).c_str());
  }
}

static void ParseSocModel(const std::string& soc_model_string, uint32_t& soc_model, const Ort::Logger& logger) {
  // First try a chip-family name lookup (e.g. "SM8750", case-insensitive).
  uint32_t name_value = qnn::soc::MapSocModelFromSocName(soc_model_string);
  if (name_value != 0) {
    soc_model = name_value;
    return;
  }

  // Fall back to strict numeric parsing for numeric IDs (e.g. "69", "43").
  uint32_t parsed = 0;
  if (!TryParseInteger(soc_model_string, parsed)) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                ("Unrecognized soc_model '" + soc_model_string +
                 "'. Expected a numeric ID (e.g. 43, 69) or a chip name (e.g. SM8550, SM8750).")
                    .c_str());
    return;
  }

  soc_model = parsed;
}

static void MatchSocModelAndHtpArch(const uint32_t soc_model,
                                    QnnHtpDevice_Arch_t& htp_arch,
                                    const Ort::Logger& logger) {
  uint32_t mapped_htp_arch = qnn::soc::MapHtpArchFromSocModel(soc_model);
  if (mapped_htp_arch == 0) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Unrecognized SoC model " + std::to_string(soc_model) + ". Skip matching with HTP arch.").c_str());
    return;
  }

  if (htp_arch == QNN_HTP_DEVICE_ARCH_NONE) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Setting HTP arch to " + std::to_string(mapped_htp_arch) + " according to given SoC model.").c_str());
    htp_arch = static_cast<QnnHtpDevice_Arch_t>(mapped_htp_arch);
  } else {
    uint32_t given_htp_arch = static_cast<uint32_t>(htp_arch);
    if (given_htp_arch != mapped_htp_arch) {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_WARNING,
                  ("Given HTP arch " + std::to_string(given_htp_arch) +
                   " did not match the given SoC model. Setting to " +
                   std::to_string(mapped_htp_arch) + " instead.")
                      .c_str());
      htp_arch = static_cast<QnnHtpDevice_Arch_t>(mapped_htp_arch);
    }
  }
}

static bool ParseBoolOption(const OrtApi& ort_api,
                            const OrtSessionOptions& session_options,
                            const std::string& key,
                            bool default_value,
                            const Ort::Logger& logger) {
  bool result = default_value;
  std::string value_str;
  GetSessionConfigEntryOrDefault(ort_api, session_options, key, default_value ? "1" : "0", value_str);

  if ("1" == value_str) {
    result = true;
  } else if ("0" == value_str) {
    result = false;
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Invalid value for " + key + " (" + value_str + "). Only 0 or 1 allowed. Using default value " +
                 (default_value ? "1" : "0") + ".")
                    .c_str());
  }
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("User specified " + key + ": " + (result ? "1" : "0")).c_str());

  return result;
}

template <typename T>
static void ParseIntegerOption(const OrtApi& ort_api,
                               const OrtSessionOptions& session_options,
                               const std::string& key,
                               T default_value,
                               T& out,
                               const Ort::Logger& logger) {
  out = default_value;
  std::string value_str;
  GetSessionConfigEntryOrDefault(ort_api, session_options, key, std::to_string(default_value), value_str);
  // An explicitly provided option may have an empty value. Treat it as default.
  if (value_str.empty()) {
    return;
  }

  if (!TryParseInteger(value_str, out)) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR,
                ("Ignoring malformed " + key + ": " + value_str).c_str());
    out = default_value;
  }
}

static std::string FormatEPConfigKey(const std::string& ep_name, const std::string& key) {
  return GetProviderOptionPrefix(ep_name) + key;
}

static constexpr const char* kHtpReusedIoLimitMb = "htp_reused_io_limit_mb";

namespace {

// Facts found by the parse stage that the adjust / check stages need but that are not option values.
struct ParseState {
  bool op_affinity_given = false;                              // op_affinity path was non-empty.
  bool soc_model_given = false;                                // Single-SoC soc_model entry was non-empty.
  bool soc_model_per_soc_given = false;                        // Multi-SoC soc_model list was non-empty.
  bool htp_graph_splitting_num_prepare_threads_given = false;  // Value was set and parsed successfully.
};

}  // namespace

static void ParsePerSocHtpConfigs(const OrtApi& ort_api,
                                  const OrtSessionOptions& session_options,
                                  const std::string& ep_name,
                                  const Ort::Logger& logger,
                                  QnnEpOptions& options,
                                  ParseState& state) {
  std::string soc_model_per_soc_str;
  GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "soc_model"), "",
                                 soc_model_per_soc_str);

  std::string htp_arch_per_soc_str;
  GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "htp_arch"), "",
                                 htp_arch_per_soc_str);

  if (soc_model_per_soc_str.find(',') == std::string::npos && htp_arch_per_soc_str.find(',') == std::string::npos) {
    // Not multi-SoC configs.
    options.enable_multi_soc_ep_context = false;
    return;
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "Parsing multi-SoC HTP backend configurations.");

  if (!soc_model_per_soc_str.empty()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("User specified soc_model: " + soc_model_per_soc_str).c_str());
    for (std::string_view soc_model_str : qnn::utils::SplitString(soc_model_per_soc_str, ",")) {
      uint32_t soc_model = QNN_SOC_MODEL_UNKNOWN;
      ParseSocModel(std::string(soc_model_str), soc_model, logger);
      options.soc_model_per_soc.push_back(soc_model);
    }
  }

  if (!htp_arch_per_soc_str.empty()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("User specified htp_arch: " + htp_arch_per_soc_str).c_str());
    for (std::string_view htp_arch_str : qnn::utils::SplitString(htp_arch_per_soc_str, ",")) {
      QnnHtpDevice_Arch_t htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
      ParseHtpArchitecture(std::string(htp_arch_str), htp_arch, logger);
      options.htp_arch_per_soc.push_back(htp_arch);
    }
  }

  if (!options.soc_model_per_soc.empty()) {
    state.soc_model_per_soc_given = true;
    if (options.htp_arch_per_soc.empty()) {
      options.htp_arch_per_soc.assign(options.soc_model_per_soc.size(), QNN_HTP_DEVICE_ARCH_NONE);
    }
    if (options.htp_arch_per_soc.size() != options.soc_model_per_soc.size()) {
      LOG_AND_THROW_ERROR(logger,
                          "Expecting soc_model and htp_arch having equal number of values in multi-SoC EP context.");
    }
    // Matching each soc_model with its htp_arch is done in AdjustOptions().
  } else {
    options.soc_model_per_soc.assign(options.htp_arch_per_soc.size(), QNN_SOC_MODEL_UNKNOWN);
  }

  const size_t num_socs = options.soc_model_per_soc.size();

  // HTP config-related options below are allowed to be given in 0, 1 or N values, where N is equal to the number
  // of htp_arch/soc_model values parsed above. If not given, default value is applied and duplicate to match the
  // expected size, If only 1 value is given, it is duplicate to match the expected size as well.

  auto parse_per_soc_option = [&](const std::string& option_name, auto default_value, auto parse_element) {
    std::string option_str;
    GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, option_name), "", option_str);
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified " + option_name + ": " + option_str).c_str());

    std::vector<decltype(default_value)> values;
    values.reserve(num_socs);

    if (option_str.empty()) {
      values.assign(num_socs, default_value);
      return values;
    }

    for (std::string_view token : qnn::utils::SplitString(option_str, ",")) {
      values.push_back(parse_element(token));
    }

    if (values.size() == 1) {
      values.assign(num_socs, values[0]);
    } else if (values.size() != num_socs) {
      LOG_AND_THROW_ERROR(logger,
                          ("Expecting " + option_name + " having equal number of values with htp_arch/soc_model.")
                              .c_str());
    }

    return values;
  };

  // Per-SoC vtcm size.
  std::vector<int32_t> vtcm_size_in_mb_per_soc = parse_per_soc_option(
      "vtcm_mb",
      options.htp_graph_configs.vtcm_size_in_mb,
      [&options, &logger](std::string_view token) {
        int32_t vtcm_size_in_mb = options.htp_graph_configs.vtcm_size_in_mb;
        ParseVtcmSize(std::string(token), vtcm_size_in_mb, logger);
        return vtcm_size_in_mb;
      });

  // Construct Per-SoC HTP configs.
  options.htp_graph_configs_per_soc.reserve(num_socs);
  for (size_t idx = 0; idx < num_socs; ++idx) {
    qnn::HtpGraphConfigs_t config = options.htp_graph_configs;
    config.vtcm_size_in_mb = vtcm_size_in_mb_per_soc[idx];
    options.htp_graph_configs_per_soc.push_back(std::move(config));
  }

  options.enable_multi_soc_ep_context = true;
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "Successfully parsed multi-SoC HTP backend configurations.");
}

// Enable use of QNN Saver if the user provides a path the QNN Saver backend library.
// Otherwise, read the QNN IR (DLC dump) options. QnnEp::InitQnnSerializerConfig() creates the config from these.
static void ParseQnnSerializerOptions(const OrtApi& ort_api,
                                      const OrtSessionOptions& session_options,
                                      const std::string& ep_name,
                                      const Ort::Logger& logger,
                                      QnnEpOptions& options) {
  static const std::string QNN_SAVER_PATH_KEY = "qnn_saver_path";
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, QNN_SAVER_PATH_KEY),
                                 "",
                                 options.qnn_saver_path);
  if (!options.qnn_saver_path.empty()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("User specified QNN Saver path: " + options.qnn_saver_path).c_str());
    return;
  }

  static const std::string DUMP_QNN_IR_DLC = "dump_qnn_ir_dlc";
  options.dump_qnn_ir_dlc = ParseBoolOption(ort_api,
                                            session_options,
                                            FormatEPConfigKey(ep_name, DUMP_QNN_IR_DLC),
                                            false,
                                            logger);

  static const std::string DUMP_QNN_IR_DLC_DIR = "dump_qnn_ir_dlc_dir";
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, DUMP_QNN_IR_DLC_DIR),
                                 "",
                                 options.dump_qnn_ir_dlc_dir);

  static const std::string QNN_IR_BACKEND_PATH = "qnn_ir_backend_path";
  options.qnn_ir_backend_path = kDefaultIrBackendPath;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, QNN_IR_BACKEND_PATH),
                                 kDefaultIrBackendPath,
                                 options.qnn_ir_backend_path);
}

// Stage 1 - parse: read each option and convert it to a value, in the order QnnEp used to read them.
// Throws only on a malformed value, or when two options set the same thing.
static void ParseOptions(const OrtApi& ort_api,
                         const OrtSessionOptions& session_options,
                         const std::string& ep_name,
                         const Ort::Logger& logger,
                         QnnEpOptions& options,
                         ParseState& state) {
  // === ORT-defined session options and workflow ===
  {
    // Get disable_cpu_ep_fallback setting from session options
    std::string disable_cpu_ep_fallback_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionsDisableCPUEPFallback,
                                   "0",
                                   disable_cpu_ep_fallback_str);
    options.disable_cpu_ep_fallback = disable_cpu_ep_fallback_str == "1";

    // Get context cache settings
    std::string context_cache_enabled_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionEpContextEnable,
                                   "0",
                                   context_cache_enabled_str);
    options.context_cache_enabled = context_cache_enabled_str == "1";
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Context cache enable: " + context_cache_enabled_str).c_str());

    std::string embed_mode;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionEpContextEmbedMode,
                                   "0",
                                   embed_mode);
    if ("1" == embed_mode) {
      options.context_embed_mode = true;
    } else if ("0" == embed_mode) {
      options.context_embed_mode = false;
    } else {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  ("Invalid ep.context_embed_mode: " + embed_mode + " only 0 or 1 allowed. Set to 1.").c_str());
    }
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified context cache embed mode " + embed_mode).c_str());

    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionEpContextFilePath,
                                   "",
                                   options.context_cache_path);
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified context cache path: " + options.context_cache_path).c_str());

    std::string genie_log_level;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   FormatEPConfigKey(ep_name, "genie_log_level"),
                                   "",
                                   genie_log_level);
    options.genie_log_level = ResolveGenieLogLevel(genie_log_level);
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified Genie Log level: " + genie_log_level).c_str());

    // For the case that workaround QNN context PD memory limit, user need split the model into pieces and
    // generate the QNN context model separately.
    // It could happen that the generated EPContext node in separate graph has same node name.
    // User can set this context_node_name_prefix for each split pieces to avoid that happens.
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionEpContextNodeNamePrefix,
                                   "",
                                   options.context_node_name_prefix);
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified QNN context node name prefix: " + options.context_node_name_prefix).c_str());

    std::string share_ep_contexts_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionShareEpContexts,
                                   "0",
                                   share_ep_contexts_str);
    options.share_ep_contexts = share_ep_contexts_str == "1";
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified option - share EP contexts across sessions: " + share_ep_contexts_str).c_str());

    std::string stop_share_ep_contexts_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   kOrtSessionOptionStopShareEpContexts,
                                   "0",
                                   stop_share_ep_contexts_str);
    options.stop_share_ep_contexts = stop_share_ep_contexts_str == "1";
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified option - stop share EP contexts across sessions: " + stop_share_ep_contexts_str).c_str());

    std::string prepare_only_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   FormatEPConfigKey(ep_name, "enable_htp_prepare_only"),
                                   "0",
                                   prepare_only_str);
    options.prepare_only = prepare_only_str == "1";
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified option - enable_htp_prepare_only: " + prepare_only_str).c_str());

    std::string prepare_and_load_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   FormatEPConfigKey(ep_name, "enable_htp_prepare_and_load"),
                                   "0",
                                   prepare_and_load_str);
    options.prepare_and_load = prepare_and_load_str == "1";
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified option - enable_htp_prepare_and_load: " + prepare_and_load_str).c_str());
  }

  // === Backend ===
  options.backend_path = kDefaultHtpBackendPath;
  {
    std::optional<std::string> backend_path_from_options{};

    // Get backend type and path from session options
    std::string backend_type;
    std::string backend_path_option;

    GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "backend_type"), "",
                                   backend_type);
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   FormatEPConfigKey(ep_name, "backend_path"),
                                   "",
                                   backend_path_option);

    // Check if both options are provided
    if (!backend_type.empty() && !backend_path_option.empty()) {
      throw std::runtime_error("Only one of 'backend_type' and 'backend_path' should be set.");
    }
    if (!backend_type.empty()) {
      if (std::string parsed_backend_path; ParseBackendTypeName(backend_type, parsed_backend_path, logger)) {
        backend_path_from_options = parsed_backend_path;
      } else {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, "Failed to parse 'backend_type' value.");
      }
    } else if (!backend_path_option.empty()) {
      backend_path_from_options = backend_path_option;
    }

    // Use the determined backend path or default
    if (backend_path_from_options.has_value()) {
      options.backend_path = std::move(*backend_path_from_options);
    } else {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Using default backend path: " + options.backend_path).c_str());
    }

    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Using backend path: " + options.backend_path).c_str());
  }

  ParseQnnSerializerOptions(ort_api, session_options, ep_name, logger, options);

  // === Profiling ===
  static const std::string PROFILING_LEVEL = "profiling_level";
  std::string profiling_level_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, PROFILING_LEVEL),
                                 "off",
                                 profiling_level_str);
  ParseProfilingLevel(profiling_level_str, options.profiling_level, logger);

  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "profiling_file_path"),
                                 "",
                                 options.profiling_file_path);
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Profiling file path: " + options.profiling_file_path).c_str());

  // === HTP performance ===
  // Get RPC control latency from session options.
  ParseIntegerOption(ort_api, session_options, FormatEPConfigKey(ep_name, "rpc_control_latency"),
                     uint32_t{0}, options.rpc_control_latency, logger);

  // default htp_performance_mode from QNN EP option.
  // set it once only for each thread as default so user don't need to set it for every session run
  std::string htp_performance_mode_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "htp_performance_mode"),
                                 "",
                                 htp_performance_mode_str);
  if (!htp_performance_mode_str.empty()) {
    ParseHtpPerformanceMode(htp_performance_mode_str, options.htp_performance_mode, logger);
  }

  // QNN context priority
  std::string context_priority_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "qnn_context_priority"),
                                 "",
                                 context_priority_str);
  if (!context_priority_str.empty()) {
    ParseQnnContextPriority(context_priority_str, options.context_priority, logger);
  }

  // === HTP misc ===
  // HTP shared resource optimization levels: 0 disables sharing, 1 shares
  // sequential graphs without VA optimization, and 2 also optimizes VA usage.
  std::string htp_share_resource_optimization_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "htp_share_resource_optimization"),
                                 "",
                                 htp_share_resource_optimization_str);

  std::string enable_vtcm_backup_buffer_sharing_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "enable_vtcm_backup_buffer_sharing"),
                                 "",
                                 enable_vtcm_backup_buffer_sharing_str);

  if (!enable_vtcm_backup_buffer_sharing_str.empty() && !htp_share_resource_optimization_str.empty()) {
    LOG_AND_THROW_ERROR(logger,
                        "Only one of 'enable_vtcm_backup_buffer_sharing' and 'htp_share_resource_optimization' should be set. "
                        "Please choose one option.");
  } else if (!htp_share_resource_optimization_str.empty()) {
    if (htp_share_resource_optimization_str != "0" &&
        htp_share_resource_optimization_str != "1" &&
        htp_share_resource_optimization_str != "2") {
      LOG_AND_THROW_ERROR(logger, "Invalid htp_share_resource_optimization: only 0, 1 or 2 are allowed.");
    }
    options.htp_share_resource_optimization = static_cast<uint8_t>(std::stoi(htp_share_resource_optimization_str));
  } else if (!enable_vtcm_backup_buffer_sharing_str.empty()) {
    options.htp_share_resource_optimization = static_cast<uint8_t>(enable_vtcm_backup_buffer_sharing_str == "1");
  }

  ORT_CXX_LOG(logger,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("htp_share_resource_optimization: " + std::to_string(options.htp_share_resource_optimization)).c_str());

  std::string disable_file_mapped_weights_str;
  GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "disable_file_mapped_weights"),
                                 "0", disable_file_mapped_weights_str);
  if (disable_file_mapped_weights_str == "1") {
    options.enable_file_mapped_weights = false;
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING, ("User specified disable_file_mapped_weights: " + std::to_string(!options.enable_file_mapped_weights)).c_str());
  }

  ParseIntegerOption(ort_api, session_options, FormatEPConfigKey(ep_name, "device_id"),
                     uint32_t{0}, options.device_id, logger);

  // Op packages
  std::string op_packages_str;
  GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "op_packages"), "",
                                 op_packages_str);
  if (!op_packages_str.empty()) {
    ParseOpPackages(op_packages_str, options.op_packages, logger);
  }

  // === HTP graph configs ===
  // HTP graph finalization optimization mode
  std::string htp_graph_finalization_opt_mode_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "htp_graph_finalization_optimization_mode"),
                                 "",
                                 htp_graph_finalization_opt_mode_str);
  if (!htp_graph_finalization_opt_mode_str.empty()) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("User specified htp_graph_finalization_optimization_mode: " + htp_graph_finalization_opt_mode_str)
                    .c_str());
    ParseHtpGraphFinalizationOptimizationMode(htp_graph_finalization_opt_mode_str,
                                              options.htp_graph_configs.htp_graph_finalization_opt_mode,
                                              logger);
  }

  // HTP FP16 precision mode
  options.htp_graph_configs.enable_htp_fp16_precision =
      ParseBoolOption(ort_api,
                      session_options,
                      FormatEPConfigKey(ep_name, "enable_htp_fp16_precision"),
                      false,
                      logger);

  // HTP monolithic lstm. Default false: lower LSTM as ORT-side per-timestep unrolled cells
  // (expand at ORT). Set to true to run the monolithic LSTM kernel on HTP.
  static constexpr const char* kEnableHtpMonolithicLstm = "enable_htp_monolithic_lstm";
  options.htp_graph_configs.enable_htp_monolithic_lstm =
      ParseBoolOption(ort_api,
                      session_options,
                      FormatEPConfigKey(ep_name, kEnableHtpMonolithicLstm),
                      false,
                      logger);
  options.model_settings.enable_htp_monolithic_lstm = options.htp_graph_configs.enable_htp_monolithic_lstm;

  // HTP fp16 clamp overflow. Default false. On HTP Arch v79+ (e.g. Glymur/v81),
  // fp16 Conv accumulator overflow becomes NaN and propagates to the output
  // (pre-v79 kept it finite). When true, saturate such overflow to the fp16 max
  // value instead of NaN. Requires QAIRT SDK >= 2.49.
  static constexpr const char* kEnableHtpFp16ClampOverflow = "enable_htp_fp16_clamp_overflow";
  options.htp_graph_configs.enable_htp_fp16_clamp_overflow =
      ParseBoolOption(ort_api,
                      session_options,
                      FormatEPConfigKey(ep_name, kEnableHtpFp16ClampOverflow),
                      false,
                      logger);

#if ORT_QNN_HTP_MATMUL_LUT_SUPPORTED
  options.htp_graph_configs.enable_htp_matmul_lut = ParseBoolOption(ort_api,
                                                                    session_options,
                                                                    FormatEPConfigKey(ep_name, "enable_htp_matmul_lut"),
                                                                    true,
                                                                    logger);
#endif

  // Option to enable cross device prepare. Requires QAIRT >= 2.51.
  static constexpr const char* ENABLE_HTP_CROSS_DEVICE_PREPARE = "enable_htp_cross_device_prepare";
  options.enable_htp_cross_device_prepare = ParseBoolOption(ort_api,
                                                            session_options,
                                                            FormatEPConfigKey(ep_name, ENABLE_HTP_CROSS_DEVICE_PREPARE),
                                                            false,
                                                            logger);

  // HTP num cores — parsed before ParsePerSocHtpConfigs so the value is available for per-SoC config construction.
  ParseIntegerOption(ort_api, session_options, FormatEPConfigKey(ep_name, "htp_num_cores"),
                     uint32_t{0}, options.htp_graph_configs.htp_num_cores, logger);

  // === SoC / HTP arch ===
  // Try to parse multi-SoC HTP options first. If not multi-SoC htp_arch/soc_model is given, fallback to normal parsing.
  ParsePerSocHtpConfigs(ort_api, session_options, ep_name, logger, options, state);
  if (!options.enable_multi_soc_ep_context) {
    // HTP architecture
    std::string htp_arch_str;
    GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "htp_arch"), "",
                                   htp_arch_str);
    if (!htp_arch_str.empty()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("User specified htp_arch: " + htp_arch_str).c_str());
      ParseHtpArchitecture(htp_arch_str, options.htp_arch, logger);
    }

    // SoC model
    std::string soc_model_str;
    GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "soc_model"), "0",
                                   soc_model_str);
    if (!soc_model_str.empty()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("User specified soc_model: " + soc_model_str).c_str());
      ParseSocModel(soc_model_str, options.soc_model, logger);
      // Matching soc_model with htp_arch is done in AdjustOptions().
      state.soc_model_given = true;
    }

    // VTCM MB
    std::string vtcm_mb_str;
    GetSessionConfigEntryOrDefault(ort_api, session_options, FormatEPConfigKey(ep_name, "vtcm_mb"), "0",
                                   vtcm_mb_str);
    if (!vtcm_mb_str.empty() && vtcm_mb_str != "0") {
      ParseVtcmSize(vtcm_mb_str, options.htp_graph_configs.vtcm_size_in_mb, logger);
    }
  }

  // Parallel graph prepare.
  std::string num_graph_prepare_threads_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "num_graph_prepare_threads"),
                                 "",
                                 num_graph_prepare_threads_str);
#if defined(_WIN32) && QNN_ARCH_ARM64
  uint8_t max_num_supported_threads = static_cast<uint8_t>(std::thread::hardware_concurrency());
  if (max_num_supported_threads) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Number of supported concurrent threads: " + std::to_string(max_num_supported_threads)).c_str());
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                "Unable to retrieve number of supported concurrent threads from hardware. Setting max to default value of 4.");
    max_num_supported_threads = 4;
  }
  // 8 threads provided the best initialization performance from testing
  // Default to max number of supported threads if less than 8. Otherwise default to 8 threads
  uint8_t def_num_graph_prepare_threads = max_num_supported_threads > 8 ? 8 : max_num_supported_threads;

  auto is_valid_number = [&logger](const std::string& s) {
    if (s.empty()) {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_ERROR,
                  "num_graph_prepare_threads must be a positive number");
      return false;
    }

    if (s[0] == '0') {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_ERROR,
                  "num_graph_prepare_threads cannot be 0 or start with 0");
      return false;
    }

    auto it = std::find_if(s.begin(), s.end(), [](const char c) {
      return !std::isdigit(c);
    });

    if (it == s.end()) {
      return true;
    }

    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_ERROR,
                "num_graph_prepare_threads must be a positive number");
    return false;
  };

  if (!num_graph_prepare_threads_str.empty() && is_valid_number(num_graph_prepare_threads_str)) {
    int64_t parsed = 0;
    // is_valid_number already guaranteed all-digits; TryParseInteger additionally guards against overflow.
    if (!TryParseInteger(num_graph_prepare_threads_str, parsed) || parsed <= 0 ||
        parsed > max_num_supported_threads) {
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_WARNING,
                  ("Specified number of graph prepare threads (" + num_graph_prepare_threads_str + ") is outside of the allowable range [1," + std::to_string(max_num_supported_threads) + "]. Defaulting to " + std::to_string(def_num_graph_prepare_threads) + " threads.").c_str());
      options.num_graph_prepare_threads = def_num_graph_prepare_threads;
    } else {
      uint8_t value = static_cast<uint8_t>(parsed);
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  ("User specified num_graph_prepare_threads: " + std::to_string(value)).c_str());
      options.num_graph_prepare_threads = value;
    }
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Using default number threads for graph prepare: " + std::to_string(def_num_graph_prepare_threads)).c_str());
    options.num_graph_prepare_threads = def_num_graph_prepare_threads;
  }
#else
  if (!num_graph_prepare_threads_str.empty()) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                "Multi-threaded graph compilation is currently only supported on Windows devices. Feature will not be enabled.");
  }
#endif  // _WIN32 && QNN_ARCH_ARM64

  // HTP spill fill buffer
  std::string enable_htp_spill_fill_buffer_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, "enable_htp_spill_fill_buffer"),
                                 "0",
                                 enable_htp_spill_fill_buffer_str);
  options.enable_spill_fill_buffer = enable_htp_spill_fill_buffer_str == "1";

  // === Model settings ===
  options.model_settings.offload_graph_io_quantization =
      ParseBoolOption(ort_api,
                      session_options,
                      FormatEPConfigKey(ep_name, "offload_graph_io_quantization"),
                      true,
                      logger);

  options.model_settings.htp_bf16_enable = ParseBoolOption(ort_api,
                                                           session_options,
                                                           FormatEPConfigKey(ep_name, "htp_bf16_enable"),
                                                           false,
                                                           logger);

  // op_affinity: path to a JSON config gating which backend claims specific op types
  std::string op_affinity_path;
  GetSessionConfigEntryOrDefault(ort_api, session_options,
                                 FormatEPConfigKey(ep_name, kQnnOpAffinityKey), "", op_affinity_path);
  if (!op_affinity_path.empty()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                (std::string(kQnnOpAffinityKey) + ": " + op_affinity_path).c_str());
    try {
      options.model_settings.op_affinity = qnn::OpAffinityMap::FromConfigFile(std::filesystem::path(op_affinity_path));
    } catch (const std::exception& e) {
      std::string message = "Failed to load op_affinity config file '" + op_affinity_path +
                            "': " + e.what();
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
      throw std::runtime_error(message);
    }
    // Validation against backend_path is done in CheckOptions().
    state.op_affinity_given = true;
  }

  options.model_settings.enable_block_quant_weight_optimization =
      ParseBoolOption(ort_api,
                      session_options,
                      FormatEPConfigKey(ep_name, "enable_block_quant_weight_optimization"),
                      false,
                      logger);

  options.model_settings.use_native_matmul = ParseBoolOption(ort_api,
                                                             session_options,
                                                             FormatEPConfigKey(ep_name, "use_native_matmul"),
                                                             false,
                                                             logger);

  const auto symmetric_uint16_key = FormatEPConfigKey(ep_name, "force_symmetric_uint16_on_matmul");
  std::string symmetric_uint16_value;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 symmetric_uint16_key,
                                 "0",
                                 symmetric_uint16_value);
  options.model_settings.force_symmetric_uint16_on_matmul = symmetric_uint16_value == "1";
  if (symmetric_uint16_value != "0" && symmetric_uint16_value != "1") {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                ("Invalid value for " + symmetric_uint16_key + " (" + symmetric_uint16_value +
                 "). Only 0 or 1 allowed. Using default value 0.")
                    .c_str());
  }
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
              ("User specified " + symmetric_uint16_key + ": " +
               (options.model_settings.force_symmetric_uint16_on_matmul ? "1" : "0"))
                  .c_str());

  // === Debug / dump ===
  options.dump_json_qnn_graph = ParseBoolOption(ort_api,
                                                session_options,
                                                FormatEPConfigKey(ep_name, "dump_json_qnn_graph"),
                                                false,
                                                logger);

  static const std::string QNN_GRAPH_DUMP_DIR = "json_qnn_graph_dir";
  std::string json_graph_dir_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, QNN_GRAPH_DUMP_DIR),
                                 "",
                                 json_graph_dir_str);
  if (!json_graph_dir_str.empty()) {
    options.json_qnn_graph_dir = json_graph_dir_str;
  }

  // Framework op trace options
  static constexpr const char* kEnableFrameworkOpTrace = "enable_framework_op_trace";
  static constexpr const char* kFrameworkOpTraceDir = "framework_op_trace_dir";

  options.enable_framework_op_trace = ParseBoolOption(ort_api,
                                                      session_options,
                                                      FormatEPConfigKey(ep_name, kEnableFrameworkOpTrace),
                                                      false,
                                                      logger);

  std::string trace_dir_str;
  GetSessionConfigEntryOrDefault(ort_api,
                                 session_options,
                                 FormatEPConfigKey(ep_name, kFrameworkOpTraceDir),
                                 "",
                                 trace_dir_str);
  if (!trace_dir_str.empty()) {
    options.framework_op_trace_dir = trace_dir_str;
  }

  // QNN EP input graph dump options. Emits the ONNX graph the EP receives in
  // GetCapabilityImpl (compile-time, pre-partition) as a QNN-Netron-schema JSON.
  static constexpr const char* kDumpQnnEpInputGraph = "dump_qnn_ep_input_graph";
  static constexpr const char* kDumpQnnEpInputGraphDir = "dump_qnn_ep_input_graph_dir";

  options.dump_qnn_ep_input_graph = ParseBoolOption(ort_api,
                                                    session_options,
                                                    FormatEPConfigKey(ep_name, kDumpQnnEpInputGraph),
                                                    false,
                                                    logger);

  if (options.dump_qnn_ep_input_graph) {
    // Resolve the dump directory only when the dump itself is enabled. An unset/empty value
    // is defaulted to the current working directory by QnnEp.
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   FormatEPConfigKey(ep_name, kDumpQnnEpInputGraphDir),
                                   "",
                                   options.dump_qnn_ep_input_graph_dir);
  }

  // === HTP misc (cont.) ===
  static const std::string QNN_HTP_EXTENDED_UDMA_MODE = "extended_udma";
  options.enable_htp_extended_udma_mode = ParseBoolOption(ort_api,
                                                          session_options,
                                                          FormatEPConfigKey(ep_name, QNN_HTP_EXTENDED_UDMA_MODE),
                                                          false,
                                                          logger);

  // Caps the reused IO buffer size at context load. See docs; 0 = SDK default.
  ParseIntegerOption(ort_api, session_options, FormatEPConfigKey(ep_name, kHtpReusedIoLimitMb),
                     uint64_t{0}, options.htp_reused_io_limit_mb, logger);

  options.htp_context_init_acceleration = ParseBoolOption(
      ort_api, session_options,
      FormatEPConfigKey(ep_name, "htp_context_init_acceleration"),
      false, logger);

  // HTP Graph Splitting (Graph Program Executor). Requires QAIRT SDK 2.49+ at runtime.
  // Supported in both JIT and AOT workflows.
  options.enable_htp_graph_splitting = ParseBoolOption(ort_api,
                                                       session_options,
                                                       FormatEPConfigKey(ep_name, "enable_htp_graph_splitting"),
                                                       false,
                                                       logger);

  // Number of threads used to prepare split subgraphs in parallel. Requires QAIRT SDK 2.51+.
  // UINT32_MAX (default) enables auto-selection: min(max(1, hardware_concurrency), num_splits).
  // Only meaningful when enable_htp_graph_splitting=1.
  {
    std::string num_threads_str;
    GetSessionConfigEntryOrDefault(ort_api,
                                   session_options,
                                   FormatEPConfigKey(ep_name, "htp_graph_splitting_num_prepare_threads"),
                                   "",
                                   num_threads_str);
    if (!num_threads_str.empty()) {
      bool parse_ok = false;
      try {
        unsigned long parsed = std::stoul(num_threads_str);
        if (parsed > static_cast<unsigned long>(UINT32_MAX)) {
          ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                      ("htp_graph_splitting_num_prepare_threads value '" + num_threads_str +
                       "' exceeds UINT32_MAX. Using UINT32_MAX (auto-select).")
                          .c_str());
        } else {
          options.htp_graph_splitting_num_prepare_threads = static_cast<uint32_t>(parsed);
          parse_ok = true;
        }
      } catch (const std::exception& e) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                    ("htp_graph_splitting_num_prepare_threads: invalid value '" + num_threads_str +
                     "' (" + e.what() + "). Using UINT32_MAX (auto-select).")
                        .c_str());
      }
      if (parse_ok) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                    ("htp_graph_splitting_num_prepare_threads: " + num_threads_str).c_str());
        state.htp_graph_splitting_num_prepare_threads_given = true;
      }
    }
  }

  // Option to skip QNN API interface version check to use other QNN library other than default.
  static const std::string SKIP_QNN_VERSION_CHECK = "skip_qnn_version_check";
  options.skip_qnn_version_check = ParseBoolOption(ort_api,
                                                   session_options,
                                                   FormatEPConfigKey(ep_name, SKIP_QNN_VERSION_CHECK),
                                                   false,
                                                   logger);

  // When dumping to DLC on a device-less host, the target backend validates op configs against an
  // arch-agnostic op table and over-rejects arch-specific (v73+) ops. This option skips that
  // validation, falling back to the serializer's generic checks. Default false keeps validation on.
  static const std::string SKIP_BACKEND_OP_VALIDATION = "skip_backend_op_validation";
  options.skip_backend_op_validation = ParseBoolOption(ort_api,
                                                       session_options,
                                                       FormatEPConfigKey(ep_name, SKIP_BACKEND_OP_VALIDATION),
                                                       false,
                                                       logger);

  // === Allocators ===
  // QnnEp chooses the allocator from these after creating the backend manager.
  static const std::string QNN_HTP_SHARED_MEMORY_ALLOCATOR_ENABLED = "enable_htp_shared_memory_allocator";
  options.model_settings.htp_shared_memory = ParseBoolOption(ort_api,
                                                             session_options,
                                                             FormatEPConfigKey(ep_name, QNN_HTP_SHARED_MEMORY_ALLOCATOR_ENABLED),
                                                             false,
                                                             logger);

  static const std::string QNN_DX12_SHARED_MEMORY_ALLOCATOR_ENABLED = "enable_dx12_shared_memory_allocator";
  options.enable_dx12_shared_memory_allocator =
      ParseBoolOption(ort_api,
                      session_options,
                      FormatEPConfigKey(ep_name, QNN_DX12_SHARED_MEMORY_ALLOCATOR_ENABLED),
                      false,
                      logger);
}

// Stage 2 - adjust: change option values based on build gates or on other options.
// Never throws. Each rule logs when it changes a value the user set.
static void AdjustOptions(const ParseState& state, const Ort::Logger& logger, QnnEpOptions& options) {
  // --- Build gates: features the QNN SDK used in this build does not support ---
#ifndef QNN_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE
  // Warn once at parse time (not per graph) if the option was requested but the SDK lacks support.
  if (options.htp_graph_configs.enable_htp_fp16_clamp_overflow) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                "enable_htp_fp16_clamp_overflow was requested but the QNN HTP SDK in use does "
                "not support it (requires QAIRT >= 2.49). Ignoring.");
  }
#endif

#ifndef QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
  if (options.enable_htp_cross_device_prepare) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "HTP cross device prepare is not available in current build.");
    options.enable_htp_cross_device_prepare = false;
  }
#endif  // QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
  ORT_CXX_LOG(logger,
              ORT_LOGGING_LEVEL_VERBOSE,
              ("enable_htp_cross_device_prepare effective value: " +
               std::to_string(options.enable_htp_cross_device_prepare))
                  .c_str());

#ifndef QNN_HTP_REUSED_IO_LIMIT_AVAILABLE
  if (options.htp_reused_io_limit_mb > 0) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                "htp_reused_io_limit_mb was set, but this build was compiled against QAIRT SDK older than 2.45. "
                "The option will be ignored.");
    options.htp_reused_io_limit_mb = 0;
  }
#endif
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
              (std::string(kHtpReusedIoLimitMb) + ": " + std::to_string(options.htp_reused_io_limit_mb)).c_str());

#ifndef QNN_HTP_CONTEXT_INIT_ACCELERATION_AVAILABLE
  if (options.htp_context_init_acceleration) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                "htp_context_init_acceleration is not supported with QAIRT SDK < 2.47. "
                "Ignoring the option.");
    options.htp_context_init_acceleration = false;
  }
#endif

#ifndef QNN_HTP_GRAPH_SPLITTING_AVAILABLE
  if (options.enable_htp_graph_splitting) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                "enable_htp_graph_splitting=1 was set but this build was compiled against QAIRT SDK < 2.49. "
                "Graph splitting is not available and the option will be ignored.");
    options.enable_htp_graph_splitting = false;
  }
#else
  if (options.enable_htp_graph_splitting) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "enable_htp_graph_splitting: 1");
  }
#endif

#ifndef QNN_HTP_GRAPH_SPLITTING_NUM_THREADS_AVAILABLE
  if (state.htp_graph_splitting_num_prepare_threads_given) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                "htp_graph_splitting_num_prepare_threads was set but this build was compiled against "
                "QAIRT SDK < 2.51. The option will be ignored.");
    options.htp_graph_splitting_num_prepare_threads = UINT32_MAX;
  }
#endif

  // --- htp_performance_mode -> rpc_polling_time ---
  if (qnn::HtpPerformanceMode::kHtpBurst == options.htp_performance_mode) {
    options.rpc_polling_time = 9999;
  }

  // --- disable_file_mapped_weights <- build gate, context_embed_mode ---
#ifndef QNN_FILE_MAPPED_WEIGHTS_AVAILABLE
  options.enable_file_mapped_weights = false;
  ORT_CXX_LOG(logger,
              ORT_LOGGING_LEVEL_WARNING, "File mapped weights feature is only available on Windows arm64 devices for QNN API versions >= 2.32. Feature will be disabled by default");
#else
  if (options.context_embed_mode && options.enable_file_mapped_weights) {
    options.enable_file_mapped_weights = false;
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING, "File mapped weights feature is incompatible with embedded EP contexts. Feature will be disabled by default.");
  }
#endif

  // --- htp_arch <- soc_model ---
  if (state.soc_model_per_soc_given) {
    for (size_t soc_idx = 0; soc_idx < options.soc_model_per_soc.size(); ++soc_idx) {
      MatchSocModelAndHtpArch(options.soc_model_per_soc[soc_idx], options.htp_arch_per_soc[soc_idx], logger);
    }
  }
  if (state.soc_model_given) {
    MatchSocModelAndHtpArch(options.soc_model, options.htp_arch, logger);
  }

  // --- enable_htp_prepare_only <- multi-SoC ---
  if (options.enable_multi_soc_ep_context) {
    // Exploit prepare-only flag to avoid unexpected usage in overall workflow (e.g., no execution).
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_INFO,
                "Enable 'enable_htp_prepare_only' by default for multi-SoC EP context.");
    options.prepare_only = true;
  }

  // --- offload_graph_io_quantization <- disable_cpu_ep_fallback ---
  if (options.disable_cpu_ep_fallback && options.model_settings.offload_graph_io_quantization) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_INFO,
                "Fallback to CPU EP is disabled, but user tried to configure QNN EP to offload graph I/O "
                "quantization/dequantization to another EP. These are conflicting options. Fallback to CPU "
                "EP will remain disabled and graph I/O quantization/dequantization will not be offloaded "
                "to another EP.");
    options.model_settings.offload_graph_io_quantization = false;
  }
}

// Stage 3 - check: validate combinations of options, after AdjustOptions().
// Throws on an unsupported combination; logs on a combination that works but is likely a mistake.
// The order matters when several checks fail: the first one wins.
static void CheckOptions(const QnnEpOptions& options, const ParseState& state, const Ort::Logger& logger) {
  // --- multi-SoC requirements. Checked first: multi-SoC forces prepare_only, which the checks below test. ---
  if (options.enable_multi_soc_ep_context) {
#if QNN_ARCH_ARM64
    if (!options.enable_htp_cross_device_prepare) {
      // Only enable on x86 platforms.
      LOG_AND_THROW_ERROR(logger, "Multi-SoC EP context is only supported on x86 platforms and offline preparation.");
    }
#endif  // QNN_ARCH_ARM64
    if (!options.context_cache_enabled) {
      LOG_AND_THROW_ERROR(logger, "Per-SoC configurations are only supported for EP context enabled.");
    }
  }

  // --- enable_htp_prepare_only / enable_htp_prepare_and_load vs context_enable / context_file_path ---
  if (options.prepare_only && !options.context_cache_enabled) {
    throw std::runtime_error(
        "enable_htp_prepare_only=1 requires ep.context_enable=1. "
        "prepare_only mode only generates the context model for ahead-of-time compilation.");
  }

  if (options.prepare_and_load && options.prepare_only) {
    throw std::runtime_error(
        "enable_htp_prepare_and_load and enable_htp_prepare_only are mutually exclusive. "
        "Set only one of them to 1.");
  }

  if (options.prepare_and_load && !options.context_cache_enabled && !options.context_cache_path.empty()) {
    throw std::runtime_error(
        "Contradictory options: prepare_and_load=1 with context_enable=0 means no artifact is persisted, "
        "but ep.context_file_path is explicitly set. Either set context_enable=1 to persist the artifact, "
        "or remove context_file_path.");
  }

  // --- htp_share_resource_optimization vs build ---
#if QNN_API_VERSION_MAJOR < 2 || ((QNN_API_VERSION_MAJOR) == 2 && (QNN_API_VERSION_MINOR < 26))
  if (options.htp_share_resource_optimization) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING,
                "User specified htp_share_resource_optimization but QNN API version is older than 2.26.");
  }
#endif

  // --- htp_num_cores vs context_enable / enable_htp_prepare_and_load ---
  if (options.htp_graph_configs.htp_num_cores > 0 && !(options.context_cache_enabled || options.prepare_and_load)) {
    LOG_AND_THROW_ERROR(logger,
                        "htp_num_cores is currently supported only for QNN EP AOT context generation/load. "
                        "Use context_enable=1 for AOT context generation, or enable_htp_prepare_and_load=1 "
                        "to prepare and load the compiled context in the same session. "
                        "Regular ONNX/JIT model execution with htp_num_cores is not supported.");
  }

  // --- context_embed_mode vs share_ep_contexts / htp_share_resource_optimization ---
  if (options.context_embed_mode && options.share_ep_contexts) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_ERROR,
                "[EP context generation:] Weight sharing enabled conflict with EP context embed mode. "
                "Inference will not work as expected!");
  }

  if (options.context_embed_mode && options.htp_share_resource_optimization) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_ERROR,
                "[EP context generation:] HTP share resource optimization enabled conflict with EP context embed mode. "
                "Inference will not work as expected!");
  }

  // --- op_affinity vs backend_type / backend_path ---
  // Reject a config that pins an op to a different non-CPU backend
  if (state.op_affinity_given) {
    if (const std::optional<qnn::QnnBackendType> session_backend = InferBackendTypeFromPath(options.backend_path);
        session_backend.has_value()) {
      const Ort::Status status = options.model_settings.op_affinity.ValidateForSessionBackend(*session_backend);
      if (!status.IsOK()) {
        const std::string message = "Op Affinity validation failed: " + status.GetErrorMessage();
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
        throw std::runtime_error(message);
      }
    }
  }

  // --- htp_bf16_enable / enable_htp_fp16_precision vs soc_model ---
  // Check BF16 compatibility early
  if (options.model_settings.htp_bf16_enable) {
    // Check SoC model
    if (options.soc_model == QNN_SOC_MODEL_UNKNOWN) {
      std::string message =
          "BF16 mode is enabled but soc_model is not specified. Both parameters must be set together for BF16 support.";
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
      throw std::runtime_error(message);
    } else if (options.soc_model < 88) {
      std::string message = "BF16 mode is enabled but SoC model is " + std::to_string(options.soc_model) +
                            " (expected 88 and above).";
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
      throw std::runtime_error(message);
    }

    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_INFO,
                ("BF16 mode enabled with compatible hardware: SoC " + std::to_string(options.soc_model)).c_str());
  }

  // Enforce SoC model to be set on x86_64 Linux (simulator) when enable FP16.
#if defined(__linux__) && !defined(__aarch64__)
  if (options.htp_graph_configs.enable_htp_fp16_precision && options.soc_model == QNN_SOC_MODEL_UNKNOWN &&
      options.soc_model_per_soc.empty()) {
    const std::string message =
        "FP16 precision mode is enabled but soc_model is not specified. "
        "Both parameters must be set together for FP16 precision support.";
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, message.c_str());
    throw std::runtime_error(message);
  }
#endif

  // --- dump directories vs their enable flags ---
  if (options.qnn_saver_path.empty()) {  // The QNN IR options are not read when QNN Saver is used.
    if (!options.dump_qnn_ir_dlc_dir.empty()) {
      if (options.dump_qnn_ir_dlc) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_INFO, ("IR DLC directory: " + options.dump_qnn_ir_dlc_dir).c_str());
      } else {
        ORT_CXX_LOG(logger,
                    ORT_LOGGING_LEVEL_WARNING,
                    "Provided a directory for dumping QNN graphs to DLC, but did not set dump_qnn_ir_dlc to 1.");
      }
    }

    if (options.qnn_ir_backend_path != kDefaultIrBackendPath) {
      if (options.dump_qnn_ir_dlc) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_INFO, ("IR  backend path: " + options.qnn_ir_backend_path).c_str());
      } else {
        ORT_CXX_LOG(logger,
                    ORT_LOGGING_LEVEL_WARNING,
                    "Provided a path to the Ir backend for dumping QNN graphs to DLC, "
                    "but did not set dump_qnn_ir_dlc to 1.");
      }
    }
  }

  if (!options.json_qnn_graph_dir.empty() && !options.dump_json_qnn_graph) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING,
                "Provided a directory for dumping QNN JSON graphs, but did not enable dumping of QNN JSON graphs.");
  }

  if (!options.enable_framework_op_trace && !options.framework_op_trace_dir.empty()) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_WARNING,
                "Provided a directory for framework op trace, but did not enable framework op tracing.");
  }
}

QnnEpOptions ParseQnnEpOptions(const OrtApi& ort_api,
                               const OrtSessionOptions& session_options,
                               const std::string& ep_name,
                               const Ort::Logger& logger) {
  QnnEpOptions options;
  ParseState state;
  ParseOptions(ort_api, session_options, ep_name, logger, options, state);
  AdjustOptions(state, logger, options);
  CheckOptions(options, state, logger);
  return options;
}

}  // namespace onnxruntime
