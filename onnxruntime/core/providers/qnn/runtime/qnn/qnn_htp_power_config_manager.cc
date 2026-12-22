// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License

#include "core/providers/qnn/runtime/qnn/qnn_htp_power_config_manager.h"

#include <exception>
#include <string>
#include <vector>

#include <QnnInterface.h>

#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {
namespace power {

HtpPowerConfigManager::HtpPowerConfigManager() {
  constexpr int kMaxNumConfigs = 3;
  power_configs_.reserve(kMaxNumConfigs);
}

HtpPowerConfigManager::~HtpPowerConfigManager() {
  StopReleaseWorker();
}

Ort::Status HtpPowerConfigManager::AddRpcPollingTime(uint32_t rpc_polling_time, const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);
  RETURN_IF(rpc_polling_time > kMaxRpcPolling,
            ("Cannot set RPC polling time to " + std::to_string(rpc_polling_time) +
             ". Max allowable RPC polling time is: " + std::to_string(kMaxRpcPolling))
                .c_str());

  RETURN_IF(rpc_polling_time_set_, "There is already a pending RPC polling time config");

  if (rpc_polling_time == last_set_rpc_polling_time_) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Requested rpc polling time is the same as last set (" + std::to_string(last_set_rpc_polling_time_) + "). Ignoring request").c_str());
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Updating rpc polling time to: " + std::to_string(rpc_polling_time) + "us.").c_str());
    auto& rpc_polling_time_cfg = power_configs_.emplace_back();
    rpc_polling_time_cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    rpc_polling_time_cfg.rpcPollingTimeConfig = rpc_polling_time;

    last_set_rpc_polling_time_ = rpc_polling_time;
    rpc_polling_time_set_ = true;
  }
  return Ort::Status();
}

Ort::Status HtpPowerConfigManager::AddRpcControlLatency(uint32_t rpc_control_latency, const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);
  RETURN_IF(rpc_control_latency_set_, "There is already a pending RPC control latency config");
  if (rpc_control_latency == last_set_rpc_control_latency_) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Requested rpc control latency is the same as last set (" +
                 std::to_string(last_set_rpc_control_latency_) + "). Ignoring request")
                    .c_str());
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Updating rpc control latency to: " + std::to_string(rpc_control_latency) + "us.").c_str());
    auto& rpc_control_latency_cfg = power_configs_.emplace_back();
    rpc_control_latency_cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    rpc_control_latency_cfg.rpcControlLatencyConfig = rpc_control_latency;

    last_set_rpc_control_latency_ = rpc_control_latency;
    rpc_control_latency_set_ = true;
  }

  return Ort::Status();
}

static std::string_view PerformanceModeToString(HtpPerformanceMode htp_performance_mode) {
  constexpr std::array<std::pair<HtpPerformanceMode, std::string_view>, 10> perf_string_map = {{{HtpPerformanceMode::kHtpDefault, "default"},
                                                                                                {HtpPerformanceMode::kHtpSustainedHighPerformance, "sustained_high_performance"},
                                                                                                {HtpPerformanceMode::kHtpBurst, "burst"},
                                                                                                {HtpPerformanceMode::kHtpHighPerformance, "high_performance"},
                                                                                                {HtpPerformanceMode::kHtpPowerSaver, "power_saver"},
                                                                                                {HtpPerformanceMode::kHtpLowPowerSaver, "low_power_saver"},
                                                                                                {HtpPerformanceMode::kHtpHighPowerSaver, "high_power_saver"},
                                                                                                {HtpPerformanceMode::kHtpLowBalanced, "low_balanced"},
                                                                                                {HtpPerformanceMode::kHtpBalanced, "balanced"},
                                                                                                {HtpPerformanceMode::kHtpExtremePowerSaver, "extreme_power_saver"}}};

  auto it = std::find_if(perf_string_map.begin(), perf_string_map.end(),
                         [htp_performance_mode](const auto& mapping) {
                           return mapping.first == htp_performance_mode;
                         });

  if (it != perf_string_map.end()) {
    return it->second;
  }

  return "UNKNOWN";
}

Ort::Status HtpPowerConfigManager::AddHtpPerformanceMode(HtpPerformanceMode htp_performance_mode,
                                                         uint32_t htp_power_config_client_id,
                                                         const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);
  RETURN_IF(htp_performance_mode_set_, "There is already a pending HTP performance mode config");
  if (htp_performance_mode == last_set_htp_performance_mode_) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Requested htp performance mode is the same as last set (" +
                 std::string(PerformanceModeToString(last_set_htp_performance_mode_)) +
                 "). Ignoring request")
                    .c_str());
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Updating htp performance mode to: " +
                 std::string(PerformanceModeToString(htp_performance_mode)) + ".")
                    .c_str());

    QnnHtpPerfInfrastructure_PowerConfig_t htp_performance_cfg{};
    RETURN_IF_ERROR(SetHtpPerformancePowerConfig(htp_performance_cfg,
                                                 htp_power_config_client_id,
                                                 htp_performance_mode));

    power_configs_.emplace_back(std::move(htp_performance_cfg));

    last_set_htp_performance_mode_ = htp_performance_mode;
    htp_performance_mode_set_ = true;
  }

  return Ort::Status();
}

Ort::Status HtpPowerConfigManager::SetPowerConfig(uint32_t htp_power_config_client_id,
                                                  const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                                  const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);
  if (!power_configs_.empty()) {
    QnnDevice_Infrastructure_t qnn_device_infra = nullptr;
    auto status = qnn_interface.deviceGetInfrastructure(&qnn_device_infra);
    RETURN_IF(QNN_SUCCESS != status, "backendGetPerfInfrastructure failed.");

    auto* htp_infra = static_cast<QnnHtpDevice_Infrastructure_t*>(qnn_device_infra);
    RETURN_IF(QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF != htp_infra->infraType,
              ("HTP infra type = " + std::to_string(htp_infra->infraType) + ", which is not perf infra type.").c_str());
    QnnHtpDevice_PerfInfrastructure_t& htp_perf_infra = htp_infra->perfInfra;

    std::vector<const QnnHtpPerfInfrastructure_PowerConfig_t*> perf_power_configs_ptr;

    for (const auto& power_config : power_configs_) {
      perf_power_configs_ptr.push_back(&power_config);
    }
    perf_power_configs_ptr.push_back(nullptr);

    status = htp_perf_infra.setPowerConfig(htp_power_config_client_id, perf_power_configs_ptr.data());
    RETURN_IF(QNN_SUCCESS != status, "SetPowerConfig failed.");

    rpc_polling_time_set_ = false;
    rpc_control_latency_set_ = false;
    htp_performance_mode_set_ = false;
    power_configs_.clear();
  } else {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "SetPowerConfig called but no configs to be set.");
  }

  return Ort::Status();
}

Ort::Status HtpPowerConfigManager::SetHtpPerformancePowerConfig(QnnHtpPerfInfrastructure_PowerConfig_t& power_config,
                                                                uint32_t htp_power_config_client_id,
                                                                const HtpPerformanceMode& htp_performance_mode) {
  power_config.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  QnnHtpPerfInfrastructure_DcvsV3_t& dcvs_v3 = power_config.dcvsV3Config;
  dcvs_v3.contextId = htp_power_config_client_id;
  dcvs_v3.setSleepDisable = 0;
  dcvs_v3.sleepDisable = 0;
  dcvs_v3.setDcvsEnable = 1;
  dcvs_v3.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
  // choose performance mode
  switch (htp_performance_mode) {
    case HtpPerformanceMode::kHtpBurst:
    case HtpPerformanceMode::kHtpSustainedHighPerformance:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMinLatency;
      dcvs_v3.dcvsEnable = kDcvsDisable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      break;
    case HtpPerformanceMode::kHtpHighPerformance:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepLowLatency;
      dcvs_v3.dcvsEnable = kDcvsDisable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
      break;
    case HtpPerformanceMode::kHtpBalanced:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMediumLatency;
      dcvs_v3.dcvsEnable = kDcvsEnable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      break;
    case HtpPerformanceMode::kHtpLowBalanced:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMediumLatency;
      dcvs_v3.dcvsEnable = kDcvsEnable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_NOM;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_NOM;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_NOM;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_NOM;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_NOM;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_NOM;
      break;
    case HtpPerformanceMode::kHtpHighPowerSaver:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMediumLatency;
      dcvs_v3.dcvsEnable = kDcvsEnable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS_PLUS;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS_PLUS;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_SVS_PLUS;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS_PLUS;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS_PLUS;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_SVS_PLUS;
      break;
    case HtpPerformanceMode::kHtpPowerSaver:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMediumLatency;
      dcvs_v3.dcvsEnable = kDcvsEnable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_SVS;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_SVS;
      break;
    case HtpPerformanceMode::kHtpLowPowerSaver:
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMediumLatency;
      dcvs_v3.dcvsEnable = kDcvsEnable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS2;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS2;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_SVS2;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_SVS2;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS2;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_SVS2;
      break;
    case HtpPerformanceMode::kHtpExtremePowerSaver:
      dcvs_v3.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
      dcvs_v3.setSleepLatency = 1;  // true
      dcvs_v3.sleepLatency = kSleepMediumLatency;
      dcvs_v3.dcvsEnable = kDcvsEnable;
      dcvs_v3.setBusParams = 1;
      dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_CORNER_DISABLE;
      dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_CORNER_DISABLE;
      dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_CORNER_DISABLE;
      dcvs_v3.setCoreParams = 1;
      dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_CORNER_DISABLE;
      dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_CORNER_DISABLE;
      dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_CORNER_DISABLE;
      break;
    default:
      ORT_CXX_API_THROW(("Invalid performance profile " +
                         std::to_string(static_cast<uint8_t>(htp_performance_mode)))
                            .c_str(),
                        ORT_EP_FAIL);
      break;
  }

  return Ort::Status();
}

void HtpPowerConfigManager::SetIdlePowerConfig(QnnHtpPerfInfrastructure_PowerConfig_t& power_config,
                                               uint32_t htp_power_config_client_id) {
  // DCVS_VOLTAGE_CORNER_DISABLE places no corner requirement. DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER
  // is not a release: it maps to SVS2 and still holds the CDSP up for every client.
  power_config.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  QnnHtpPerfInfrastructure_DcvsV3_t& dcvs_v3 = power_config.dcvsV3Config;
  dcvs_v3.contextId = htp_power_config_client_id;
  dcvs_v3.dcvsEnable = kDcvsEnable;
  dcvs_v3.setDcvsEnable = 1;
  dcvs_v3.sleepLatency = kSleepHigherLatency;
  dcvs_v3.setSleepLatency = 1;
  dcvs_v3.sleepDisable = 0;
  dcvs_v3.setSleepDisable = 0;
  dcvs_v3.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
  dcvs_v3.busVoltageCornerMin = DCVS_VOLTAGE_CORNER_DISABLE;
  dcvs_v3.busVoltageCornerTarget = DCVS_VOLTAGE_CORNER_DISABLE;
  dcvs_v3.busVoltageCornerMax = DCVS_VOLTAGE_CORNER_DISABLE;
  dcvs_v3.setBusParams = 1;
  dcvs_v3.coreVoltageCornerMin = DCVS_VOLTAGE_CORNER_DISABLE;
  dcvs_v3.coreVoltageCornerTarget = DCVS_VOLTAGE_CORNER_DISABLE;
  dcvs_v3.coreVoltageCornerMax = DCVS_VOLTAGE_CORNER_DISABLE;
  dcvs_v3.setCoreParams = 1;
}

Ort::Status HtpPowerConfigManager::AppendRpcConfigs(std::vector<QnnHtpPerfInfrastructure_PowerConfig_t>& configs,
                                                    uint32_t rpc_polling_time,
                                                    uint32_t rpc_control_latency) {
  RETURN_IF(rpc_polling_time > kMaxRpcPolling,
            ("Cannot set RPC polling time to " + std::to_string(rpc_polling_time) +
             ". Max allowable RPC polling time is: " + std::to_string(kMaxRpcPolling))
                .c_str());

  if (rpc_polling_time != last_set_rpc_polling_time_) {
    auto& cfg = configs.emplace_back();
    cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    cfg.rpcPollingTimeConfig = rpc_polling_time;
  }

  if (rpc_control_latency != last_set_rpc_control_latency_) {
    auto& cfg = configs.emplace_back();
    cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    cfg.rpcControlLatencyConfig = rpc_control_latency;
  }

  return Ort::Status();
}

Ort::Status HtpPowerConfigManager::SubmitPowerConfigs(
    uint32_t htp_power_config_client_id,
    const std::vector<QnnHtpPerfInfrastructure_PowerConfig_t>& configs,
    const QNN_INTERFACE_VER_TYPE& qnn_interface) {
  if (configs.empty()) {
    return Ort::Status();
  }

  QnnDevice_Infrastructure_t qnn_device_infra = nullptr;
  auto status = qnn_interface.deviceGetInfrastructure(&qnn_device_infra);
  RETURN_IF(QNN_SUCCESS != status, "backendGetPerfInfrastructure failed.");

  auto* htp_infra = static_cast<QnnHtpDevice_Infrastructure_t*>(qnn_device_infra);
  RETURN_IF(QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF != htp_infra->infraType,
            ("HTP infra type = " + std::to_string(htp_infra->infraType) + ", which is not perf infra type.").c_str());

  std::vector<const QnnHtpPerfInfrastructure_PowerConfig_t*> config_ptrs;
  config_ptrs.reserve(configs.size() + 1);
  for (const auto& config : configs) {
    config_ptrs.push_back(&config);
  }
  config_ptrs.push_back(nullptr);

  status = htp_infra->perfInfra.setPowerConfig(htp_power_config_client_id, config_ptrs.data());
  RETURN_IF(QNN_SUCCESS != status, "SetPowerConfig failed.");
  return Ort::Status();
}

Ort::Status HtpPowerConfigManager::ApplyIdleVote(uint32_t htp_power_config_client_id,
                                                 uint32_t rpc_polling_time,
                                                 uint32_t rpc_control_latency,
                                                 const QNN_INTERFACE_VER_TYPE& qnn_interface) {
  // Forget the id even if submission fails so the release worker does not retry a broken id.
  boosted_ids_.erase(htp_power_config_client_id);

  // The staging path must not dedupe its next mode against a vote that is no longer standing.
  last_set_htp_performance_mode_ = HtpPerformanceMode::kHtpDefault;

  std::vector<QnnHtpPerfInfrastructure_PowerConfig_t> configs;
  RETURN_IF_ERROR(AppendRpcConfigs(configs, rpc_polling_time, rpc_control_latency));
  SetIdlePowerConfig(configs.emplace_back(), htp_power_config_client_id);
  RETURN_IF_ERROR(SubmitPowerConfigs(htp_power_config_client_id, configs, qnn_interface));

  last_set_rpc_polling_time_ = rpc_polling_time;
  last_set_rpc_control_latency_ = rpc_control_latency;
  return Ort::Status();
}

bool HtpPowerConfigManager::AbortDeferredRelease() {
  std::lock_guard<std::mutex> lock(release_mutex_);
  const bool pending = release_deadline_.has_value() && std::chrono::steady_clock::now() < *release_deadline_;
  release_deadline_.reset();
  return pending;
}

void HtpPowerConfigManager::ScheduleDeferredRelease(bool restart) {
  if (boosted_ids_.empty() || !release_worker_active_) {
    return;
  }

  std::lock_guard<std::mutex> lock(release_mutex_);
  if (!restart && release_deadline_.has_value()) {
    return;
  }

  release_deadline_ = std::chrono::steady_clock::now() + std::chrono::microseconds(kDefaultTimerTimeoutUs);
  release_cv_.notify_all();
}

void HtpPowerConfigManager::StartReleaseWorker(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                               const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(release_mutex_);
  if (release_thread_.joinable()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "Release worker already created");
    return;
  }

  release_qnn_interface_ = &qnn_interface;
  release_deadline_.reset();
  try {
    release_thread_ = std::thread(&HtpPowerConfigManager::ReleaseWorkerLoop, this, release_generation_);
  } catch (const std::exception& e) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                (std::string("Failed to create release worker: ") + e.what()).c_str());
    release_qnn_interface_ = nullptr;
    return;
  }
  release_worker_active_ = true;
}

void HtpPowerConfigManager::ReleaseWorkerLoop(uint64_t generation) {
  std::unique_lock<std::mutex> release_lock(release_mutex_);
  while (generation == release_generation_) {
    if (!release_deadline_.has_value()) {
      release_cv_.wait(release_lock);
      continue;
    }

    const auto deadline = *release_deadline_;
    if (std::chrono::steady_clock::now() < deadline) {
      release_cv_.wait_until(release_lock, deadline);
      continue;
    }

    release_deadline_.reset();
    const QNN_INTERFACE_VER_TYPE* qnn_interface = release_qnn_interface_;
    release_lock.unlock();

    {
      // Contention means a transition is starting (must not release) or finishing (its end
      // re-arms), so skip rather than wait.
      std::unique_lock<std::mutex> vote_lock(vote_mutex_, std::try_to_lock);
      bool rearmed = false;
      if (vote_lock.owns_lock()) {
        // A transition that completed between the deadline and this lock re-armed the release; honor it.
        std::lock_guard<std::mutex> rearm_lock(release_mutex_);
        rearmed = release_deadline_.has_value();
      }

      if (!vote_lock.owns_lock()) {
        ORT_CXX_LOG(OrtLoggingManager::GetDefaultLogger(), ORT_LOGGING_LEVEL_VERBOSE,
                    "Release worker contended with a state transition; skipping release (will re-arm).");
      } else if (!rearmed && qnn_interface != nullptr && inflight_count_ == 0) {
        // Each id is an independent DCVS voter, so release every boosted id, not just one.
        const std::vector<uint32_t> ids(boosted_ids_.begin(), boosted_ids_.end());
        for (uint32_t id : ids) {
          Ort::Status status = ApplyIdleVote(id, kDisableRpcPolling, kDisableRpcControlLatency, *qnn_interface);
          if (!status.IsOK()) {
            ORT_CXX_LOG(OrtLoggingManager::GetDefaultLogger(), ORT_LOGGING_LEVEL_WARNING,
                        "Failed to release HTP perf vote for a power-config id on timeout.");
          }
        }
        boosted_ids_.clear();
      }
    }

    release_lock.lock();
  }
}

void HtpPowerConfigManager::StopReleaseWorker() {
  std::thread worker;
  {
    std::lock_guard<std::mutex> vote_lock(vote_mutex_);
    boosted_ids_.clear();
    inflight_count_ = 0;

    std::lock_guard<std::mutex> release_lock(release_mutex_);
    release_worker_active_ = false;
    ++release_generation_;
    release_deadline_.reset();
    release_qnn_interface_ = nullptr;
    worker = std::move(release_thread_);
  }
  release_cv_.notify_all();

  // Join outside the locks: the worker needs release_mutex_ to observe the stale generation.
  if (worker.joinable()) {
    worker.join();
  }
}

Ort::Status HtpPowerConfigManager::BeginVote(uint32_t htp_power_config_client_id,
                                             HtpPerformanceMode perf_mode,
                                             uint32_t rpc_polling_time,
                                             uint32_t rpc_control_latency,
                                             bool is_run,
                                             const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                             const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);
  const bool boosted = IsBoostedMode(perf_mode);
  RETURN_IF(boosted && !release_worker_active_,
            "Timer is not active. Cannot apply sustained/burst performance config.");
  ++inflight_count_;

  // kHtpDefault never votes, so it keeps tracking any standing boosted vote on this id for release.
  if (perf_mode == HtpPerformanceMode::kHtpDefault) {
    AbortDeferredRelease();
    return Ort::Status();
  }

  if (boosted) {
    if (is_run) {
      boosted_ids_.insert(htp_power_config_client_id);
    }
    // A pending release means the burst/SHP vote is still standing; cancel it and keep the vote.
    if (AbortDeferredRelease()) {
      return Ort::Status();
    }
  } else {
    AbortDeferredRelease();
    boosted_ids_.erase(htp_power_config_client_id);
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
              ("Applying htp performance mode: " + std::string(PerformanceModeToString(perf_mode))).c_str());

  std::vector<QnnHtpPerfInfrastructure_PowerConfig_t> configs;
  RETURN_IF_ERROR(AppendRpcConfigs(configs, rpc_polling_time, rpc_control_latency));
  RETURN_IF_ERROR(SetHtpPerformancePowerConfig(configs.emplace_back(), htp_power_config_client_id, perf_mode));
  RETURN_IF_ERROR(SubmitPowerConfigs(htp_power_config_client_id, configs, qnn_interface));

  last_set_rpc_polling_time_ = rpc_polling_time;
  last_set_rpc_control_latency_ = rpc_control_latency;
  last_set_htp_performance_mode_ = HtpPerformanceMode::kHtpDefault;
  return Ort::Status();
}

Ort::Status HtpPowerConfigManager::EndVote(uint32_t htp_power_config_client_id,
                                           HtpPerformanceMode perf_mode,
                                           uint32_t rpc_polling_time,
                                           uint32_t rpc_control_latency,
                                           bool is_run,
                                           const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                           const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);
  const bool boosted = IsBoostedMode(perf_mode);
  RETURN_IF(boosted && !release_worker_active_,
            "Timer is not active. Cannot apply sustained/burst performance config.");
  if (inflight_count_ > 0) {
    --inflight_count_;
  }

  // kHtpDefault never votes, so there is nothing to withdraw; re-arm the release for standing votes.
  if (perf_mode == HtpPerformanceMode::kHtpDefault) {
    AbortDeferredRelease();
    ScheduleDeferredRelease(false);
    return Ort::Status();
  }

  // Burst/SHP runs keep their vote; the release is measured from the most recent run end.
  if (boosted && is_run) {
    boosted_ids_.insert(htp_power_config_client_id);
    ScheduleDeferredRelease(true);
    return Ort::Status();
  }

  // Non-boosted ends cancel the shared release before idling, then restart it for other ids.
  if (!boosted) {
    AbortDeferredRelease();
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, "Applying idle htp power vote.");
  Ort::Status status = ApplyIdleVote(htp_power_config_client_id, rpc_polling_time, rpc_control_latency,
                                     qnn_interface);
  ScheduleDeferredRelease(false);
  return status;
}

void HtpPowerConfigManager::ReleaseVote(uint32_t htp_power_config_client_id,
                                        const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                        const Ort::Logger& logger) {
  std::lock_guard<std::mutex> lock(vote_mutex_);

  // Pass the cached RPC values so no RPC change is staged; another session may be mid-run.
  Ort::Status status = ApplyIdleVote(htp_power_config_client_id, last_set_rpc_polling_time_,
                                     last_set_rpc_control_latency_, qnn_interface);
  if (!status.IsOK()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                ("Failed to release HTP power vote before destroying power-config id: " +
                 status.GetErrorMessage())
                    .c_str());
  }
}

}  // namespace power
}  // namespace qnn
}  // namespace onnxruntime
