// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <vector>

#include <HTP/QnnHtpDevice.h>
#include <HTP/QnnHtpPerfInfrastructure.h>
#include <QnnInterface.h>

#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {
namespace power {

// Manages staging of any new power configurations and
// updates power configurations for the HTP backend
class HtpPowerConfigManager {
 public:
  HtpPowerConfigManager();
  ~HtpPowerConfigManager();

  // Stages a new rpc polling time for next power config update
  // If the value is the same as the last previously set, then
  // there will be no new rpc polling time staged
  Ort::Status AddRpcPollingTime(uint32_t rpc_polling_time, const Ort::Logger& logger);

  // Stages a new rpc control latency for next power config update
  // If the value is the same as the last previously set, then
  // there will be no new rpc control latency staged
  Ort::Status AddRpcControlLatency(uint32_t rpc_control_latency, const Ort::Logger& logger);

  // Stages a new performance mode for next power config update
  // If the value is the same as the last previously set, then
  // there will be no new performance mode staged
  Ort::Status AddHtpPerformanceMode(HtpPerformanceMode htp_performance_mode,
                                    uint32_t htp_power_config_client_id,
                                    const Ort::Logger& logger);

  // Takes all configs staged for update and attempts to update
  // the HTP power configurations. If there is nothing staged,
  // then no attempt will be made.
  Ort::Status SetPowerConfig(uint32_t htp_power_config_client_id,
                             const QNN_INTERFACE_VER_TYPE& qnn_interface,
                             const Ort::Logger& logger);

  // Compile/run start: votes the perf mode on this id. kHtpDefault never votes. A burst/SHP start
  // while the shared release is pending only cancels it and keeps the standing vote.
  Ort::Status BeginVote(uint32_t htp_power_config_client_id,
                        HtpPerformanceMode perf_mode,
                        uint32_t rpc_polling_time,
                        uint32_t rpc_control_latency,
                        bool is_run,
                        const QNN_INTERFACE_VER_TYPE& qnn_interface,
                        const Ort::Logger& logger);

  // Compile/run end: applies the idle vote (no corner requirement). Burst/SHP runs defer it by
  // kDefaultTimerTimeoutUs so back-to-back runs keep their clocks; compiles release immediately.
  Ort::Status EndVote(uint32_t htp_power_config_client_id,
                      HtpPerformanceMode perf_mode,
                      uint32_t rpc_polling_time,
                      uint32_t rpc_control_latency,
                      bool is_run,
                      const QNN_INTERFACE_VER_TYPE& qnn_interface,
                      const Ort::Logger& logger);

  // Applies the idle vote and forgets this id. Call before destroying the id.
  void ReleaseVote(uint32_t htp_power_config_client_id,
                   const QNN_INTERFACE_VER_TYPE& qnn_interface,
                   const Ort::Logger& logger);

  // Starts the deferred-release worker once per manager. Burst/SHP votes fail until it runs.
  void StartReleaseWorker(const QNN_INTERFACE_VER_TYPE& qnn_interface, const Ort::Logger& logger);

  // Joins the deferred-release worker. Call before the QNN backend library is unloaded.
  void StopReleaseWorker();

  // Fills an idle DCVS v3 vote: DCVS on, power-saver mode, all corners DISABLE.
  static void SetIdlePowerConfig(QnnHtpPerfInfrastructure_PowerConfig_t& power_config,
                                 uint32_t htp_power_config_client_id);

  static bool IsBoostedMode(HtpPerformanceMode perf_mode) {
    return perf_mode == HtpPerformanceMode::kHtpBurst ||
           perf_mode == HtpPerformanceMode::kHtpSustainedHighPerformance;
  }

 private:
  // Caller holds vote_mutex_. Appends RPC configs that differ from the last set values.
  Ort::Status AppendRpcConfigs(std::vector<QnnHtpPerfInfrastructure_PowerConfig_t>& configs,
                               uint32_t rpc_polling_time,
                               uint32_t rpc_control_latency);

  // Caller holds vote_mutex_. Submits configs for this id without staging.
  static Ort::Status SubmitPowerConfigs(uint32_t htp_power_config_client_id,
                                        const std::vector<QnnHtpPerfInfrastructure_PowerConfig_t>& configs,
                                        const QNN_INTERFACE_VER_TYPE& qnn_interface);

  // Caller holds vote_mutex_. Votes idle on this id and drops it from boosted_ids_.
  Ort::Status ApplyIdleVote(uint32_t htp_power_config_client_id,
                            uint32_t rpc_polling_time,
                            uint32_t rpc_control_latency,
                            const QNN_INTERFACE_VER_TYPE& qnn_interface);

  // Caller holds vote_mutex_. Cancels any pending release; returns whether one was pending.
  bool AbortDeferredRelease();

  // Caller holds vote_mutex_. Arms the release kDefaultTimerTimeoutUs from now. With restart=false
  // a pending release is kept and nothing is armed unless an id is boosted.
  void ScheduleDeferredRelease(bool restart);

  void ReleaseWorkerLoop(uint64_t generation);

  // Sets voltage corner votes for HTP based on the given performance mode
  Ort::Status SetHtpPerformancePowerConfig(QnnHtpPerfInfrastructure_PowerConfig_t& power_config,
                                           uint32_t htp_power_config_client_id,
                                           const HtpPerformanceMode& htp_performance_mode);

  uint32_t last_set_rpc_polling_time_ = kDisableRpcPolling;
  uint32_t last_set_rpc_control_latency_ = kDisableRpcControlLatency;
  HtpPerformanceMode last_set_htp_performance_mode_ = HtpPerformanceMode::kHtpDefault;

  bool rpc_polling_time_set_ = false;
  bool rpc_control_latency_set_ = false;
  bool htp_performance_mode_set_ = false;

  std::vector<QnnHtpPerfInfrastructure_PowerConfig_t> power_configs_;

  // Guards boosted_ids_, inflight_count_, the last_set_* values and power_configs_.
  // Lock order: vote_mutex_ before release_mutex_.
  std::mutex vote_mutex_;

  // Ids whose burst/SHP run vote is released by the deferred-release worker.
  std::unordered_set<uint32_t> boosted_ids_;

  // Compiles/runs in flight across all ids; the deferred release waits for 0.
  uint32_t inflight_count_ = 0;

  // Guards the release_* members below.
  std::mutex release_mutex_;
  std::condition_variable release_cv_;
  std::thread release_thread_;
  // Set while the worker runs; burst/SHP votes are rejected otherwise.
  std::atomic<bool> release_worker_active_{false};
  // Bumped by StopReleaseWorker; a worker exits once its generation is stale.
  uint64_t release_generation_ = 0;
  std::optional<std::chrono::steady_clock::time_point> release_deadline_;
  const QNN_INTERFACE_VER_TYPE* release_qnn_interface_ = nullptr;
};
}  // namespace power
}  // namespace qnn
}  // namespace onnxruntime
