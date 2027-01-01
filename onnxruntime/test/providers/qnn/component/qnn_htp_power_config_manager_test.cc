// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Host-side unit tests for HtpPowerConfigManager::SetState's in-flight run
// counter (qnn_htp_power_config_manager.cc).
//
// These tests need no QNN device. The manager is driven entirely through its
// existing public API (Init / CreateTimerThread / SetState / ReleaseTimerThread)
// and a stub QNN interface whose deviceGetInfrastructure returns an in-process
// perf-infrastructure table. The timer is a plain host thread (Timer::Initialize
// just spawns std::thread).
//
// Regression coverage for the leak fixed in qnn_model.cc: SetState(RUN_START)
// increments inflight_run_count_ before dispatching to the perf setter, so if a
// pre-run call fails (or unwinds) without a paired RUN_DONE, the counter is left
// elevated. A leaked count permanently gates the release timer's TIMEOUT relax,
// which is only allowed to fire when inflight_run_count_ == 0 (see SetState's
// TIMEOUT case). That relax is the counter's ONLY externally observable effect,
// so these tests assert on it directly: they drive SetState(TIMEOUT) (the same
// entry point the timer thread's callback uses) and check whether the stubbed
// setPowerConfig was invoked. This proves the count actually gates the relax,
// not merely that a private integer changed.
//
// The counter is a single manager-wide value (not per-id): every RUN_START /
// INIT_START increments it and every RUN_DONE / INIT_DONE decrements it (clamped
// at 0). So a leak is modelled by a RUN_START with no matching done, and the
// gate clears only once starts and dones balance out.

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <QnnInterface.h>
#include <HTP/QnnHtpDevice.h>
#include <HTP/QnnHtpPerfInfrastructure.h>

#include "core/providers/qnn/builder/timer.h"
#include "core/providers/qnn/runtime/qnn/qnn_htp_power_config_manager.h"
#include "core/providers/qnn/runtime/qnn/qnn_htp_power_state_guard.h"
#include "core/providers/qnn/ort_api.h"

#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

using qnn::HtpPerformanceMode;
using qnn::power::GraphState;
using qnn::power::HtpPerfConfig_t;
using qnn::power::HtpPowerConfigManager;

namespace {

// ---------------------------------------------------------------------------
// StubHtpPerfInterface
//
// Backs a QNN interface whose deviceGetInfrastructure returns a perf-infra table
// pointing at a process-static counter. setPowerConfig increments that counter
// so a test can observe whether the manager actually pushed a power vote. This
// is the only signal the in-flight run counter produces to the outside world:
// SetState(TIMEOUT) relaxes (calls setPowerConfig) only when the count is 0.
//
// gtest runs tests sequentially in one process, so a single file-static counter
// is safe; each test zeroes it via the RAII guard below.
// ---------------------------------------------------------------------------
struct StubHtpPerfInterface {
  static int set_power_config_calls;
  static int get_infrastructure_calls;
  static int fail_get_infrastructure_on_call;
  static QnnHtpDevice_Infrastructure_t infra;

  // One recorded setPowerConfig call: the power-config id and every config in the
  // null-terminated array. The release timer calls the stub from its own thread,
  // so calls_mutex guards set_power_config_calls and calls.
  struct Call {
    uint32_t id;
    std::vector<QnnHtpPerfInfrastructure_PowerConfig_t> cfgs;
  };
  static std::mutex calls_mutex;
  static std::vector<Call> calls;

  static std::vector<Call> CallsSnapshot() {
    std::lock_guard<std::mutex> lk(calls_mutex);
    return calls;
  }

  // Returns the first DCVS_V3 config of a call, or nullptr if it has none.
  static const QnnHtpPerfInfrastructure_DcvsV3_t* FindDcvs(const Call& call) {
    for (const auto& cfg : call.cfgs) {
      if (cfg.option == QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3) {
        return &cfg.dcvsV3Config;
      }
    }
    return nullptr;
  }

  static Qnn_ErrorHandle_t SetPowerConfig(uint32_t power_config_id,
                                          const QnnHtpPerfInfrastructure_PowerConfig_t** config) {
    Call call{power_config_id, {}};
    for (size_t i = 0; config != nullptr && config[i] != nullptr; ++i) {
      call.cfgs.push_back(*config[i]);
    }
    std::lock_guard<std::mutex> lk(calls_mutex);
    ++set_power_config_calls;
    calls.push_back(std::move(call));
    return QNN_SUCCESS;
  }

  static Qnn_ErrorHandle_t CreatePowerConfigId(uint32_t /*device_id*/, uint32_t /*core_id*/,
                                               uint32_t* power_config_id) {
    if (power_config_id != nullptr) {
      *power_config_id = 1;
    }
    return QNN_SUCCESS;
  }

  static Qnn_ErrorHandle_t GetInfrastructure(const QnnDevice_Infrastructure_t* device_infra) {
    // The manager casts the returned handle to QnnHtpDevice_Infrastructure_t*;
    ++get_infrastructure_calls;
    if (get_infrastructure_calls == fail_get_infrastructure_on_call) {
      return QNN_COMMON_ERROR_GENERAL;
    }

    // hand back the process-static table.
    *const_cast<QnnDevice_Infrastructure_t*>(device_infra) =
        reinterpret_cast<QnnDevice_Infrastructure_t>(&infra);
    return QNN_SUCCESS;
  }

  // Builds a zero-initialised QNN interface wired to the stubs above.
  static QNN_INTERFACE_VER_TYPE MakeInterface() {
    infra = QnnHtpDevice_Infrastructure_t{};
    infra.infraType = QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF;
    infra.perfInfra.createPowerConfigId = &CreatePowerConfigId;
    infra.perfInfra.setPowerConfig = &SetPowerConfig;

    QNN_INTERFACE_VER_TYPE qnn_interface = QNN_INTERFACE_VER_TYPE_INIT;
    qnn_interface.deviceGetInfrastructure = &GetInfrastructure;
    return qnn_interface;
  }
};

int StubHtpPerfInterface::set_power_config_calls = 0;
QnnHtpDevice_Infrastructure_t StubHtpPerfInterface::infra{};

int StubHtpPerfInterface::get_infrastructure_calls = 0;
int StubHtpPerfInterface::fail_get_infrastructure_on_call = -1;
std::mutex StubHtpPerfInterface::calls_mutex;
std::vector<StubHtpPerfInterface::Call> StubHtpPerfInterface::calls;

// Zeroes the observable call counter for a test's duration.
struct ResetStubCounters {
  ResetStubCounters() {
    StubHtpPerfInterface::set_power_config_calls = 0;
    StubHtpPerfInterface::get_infrastructure_calls = 0;
    StubHtpPerfInterface::fail_get_infrastructure_on_call = -1;
    StubHtpPerfInterface::calls.clear();
  }
  ~ResetStubCounters() {
    StubHtpPerfInterface::set_power_config_calls = 0;
    StubHtpPerfInterface::get_infrastructure_calls = 0;
    StubHtpPerfInterface::fail_get_infrastructure_on_call = -1;
    StubHtpPerfInterface::calls.clear();
  }
};

// A burst perf config. Burst/sustained is the mode that (a) requires an active
// timer and (b) drives the inflight_run_count_ increment in SetState.
HtpPerfConfig_t MakeBurstConfig(uint32_t client_id = 1) {
  HtpPerfConfig_t config{};
  config.htp_power_config_client_id = client_id;
  config.perf_mode = HtpPerformanceMode::kHtpBurst;
  config.rpc_polling_time = 0;
  config.rpc_control_latency = 0;
  return config;
}

HtpPerfConfig_t MakeHighPerformanceConfig(uint32_t client_id = 1) {
  HtpPerfConfig_t config{};
  config.htp_power_config_client_id = client_id;
  config.perf_mode = HtpPerformanceMode::kHtpHighPerformance;
  return config;
}

// Fires SetState(TIMEOUT) synchronously — the exact call the timer thread's
// callback makes — and returns how many setPowerConfig calls the relax issued.
// TIMEOUT does not require the timer to be *running*, only timer_active_ (set by
// CreateTimerThread) so the sustained/burst validity check passes. A non-zero
// return means the manager saw inflight_run_count_ == 0 and relaxed the boosted
// ids; zero means the count gated (skipped) the relax.
int FireTimeoutRelaxCalls(HtpPowerConfigManager& manager, const Ort::Logger& logger) {
  int before = StubHtpPerfInterface::set_power_config_calls;
  // TIMEOUT is delivered with the sustained perf mode, mirroring TimerCallback.
  HtpPerfConfig_t timeout_config = MakeBurstConfig();
  timeout_config.perf_mode = HtpPerformanceMode::kHtpSustainedHighPerformance;
  manager.SetState(GraphState::TIMEOUT, timeout_config, logger);
  return StubHtpPerfInterface::set_power_config_calls - before;
}

// Regression guard for the elevated idle CDSP clock: the idle vote must carry NO
// corner requirement. Every bus/core min/target/max corner must be
// DCVS_VOLTAGE_CORNER_DISABLE. DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER is not
// acceptable here: it maps to SVS2 and keeps the CDSP at ~576 MHz for every
// client. Also checks the idle sleep latency (65535).
void ExpectIdleVote(const QnnHtpPerfInfrastructure_DcvsV3_t& dcvs) {
  EXPECT_EQ(dcvs.busVoltageCornerMin, DCVS_VOLTAGE_CORNER_DISABLE);
  EXPECT_EQ(dcvs.busVoltageCornerTarget, DCVS_VOLTAGE_CORNER_DISABLE);
  EXPECT_EQ(dcvs.busVoltageCornerMax, DCVS_VOLTAGE_CORNER_DISABLE);
  EXPECT_EQ(dcvs.coreVoltageCornerMin, DCVS_VOLTAGE_CORNER_DISABLE);
  EXPECT_EQ(dcvs.coreVoltageCornerTarget, DCVS_VOLTAGE_CORNER_DISABLE);
  EXPECT_EQ(dcvs.coreVoltageCornerMax, DCVS_VOLTAGE_CORNER_DISABLE);
  EXPECT_EQ(dcvs.sleepLatency, 65535u);  // qnn::kSleepHigherLatency
}

// True if `call` carries a DCVS config with every corner disabled (the idle vote).
bool IsIdleVote(const StubHtpPerfInterface::Call& call) {
  const auto* dcvs = StubHtpPerfInterface::FindDcvs(call);
  return dcvs != nullptr &&
         dcvs->busVoltageCornerMin == DCVS_VOLTAGE_CORNER_DISABLE &&
         dcvs->busVoltageCornerTarget == DCVS_VOLTAGE_CORNER_DISABLE &&
         dcvs->busVoltageCornerMax == DCVS_VOLTAGE_CORNER_DISABLE &&
         dcvs->coreVoltageCornerMin == DCVS_VOLTAGE_CORNER_DISABLE &&
         dcvs->coreVoltageCornerTarget == DCVS_VOLTAGE_CORNER_DISABLE &&
         dcvs->coreVoltageCornerMax == DCVS_VOLTAGE_CORNER_DISABLE;
}

void ClearRecordedCalls() {
  std::lock_guard<std::mutex> lk(StubHtpPerfInterface::calls_mutex);
  StubHtpPerfInterface::calls.clear();
}

// Polls (bounded) until an idle-vote call for `id` has been recorded. The fixture's
// release timer is real (300 ms), so a re-armed timer delivers this vote
// asynchronously; if the timer was stranded, no call ever arrives and this times out.
bool WaitForIdleVoteForId(uint32_t id, std::chrono::milliseconds timeout = std::chrono::milliseconds(3000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto& call : StubHtpPerfInterface::CallsSnapshot()) {
      if (call.id == id && IsIdleVote(call)) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Drives a burst RUN_START / RUN_DONE for `id`, leaving it registered as boosted
// with the release timer armed.
void BoostId(HtpPowerConfigManager& manager, const Ort::Logger& logger, uint32_t id) {
  HtpPerfConfig_t config = MakeBurstConfig(id);
  manager.SetState(GraphState::RUN_START, config, logger);
  manager.SetState(GraphState::RUN_DONE, config, logger);
}

// Common fixture wiring: stub interface + active timer.
struct ManagerFixture {
  // Timer setup obtains the module's default logger, which may be null in a
  // focused test run. Stub its severity query before the timer is created.
  static OrtApi MakeTimerOrtApi() {
    OrtApi api = *OrtGetApiBase()->GetApi(ORT_API_VERSION);
    api.Logger_GetLoggingSeverityLevel = [](const OrtLogger*, OrtLoggingLevel* severity) noexcept -> OrtStatus* {
      *severity = ORT_LOGGING_LEVEL_FATAL;
      return nullptr;
    };
    return api;
  }

  OrtApi ort_api = MakeTimerOrtApi();
  OrtGlobalApiOverride api_override{&ort_api};
  HtpPowerConfigManager manager;
  Ort::Logger logger = MakeNullLogger();
  QNN_INTERFACE_VER_TYPE qnn_interface = StubHtpPerfInterface::MakeInterface();

  ManagerFixture() {
    manager.Init(qnn_interface);
    manager.CreateTimerThread(/*htp_power_config_client_id=*/1);
  }
  ~ManagerFixture() { manager.ReleaseTimerThread(); }
};

// Guard tests do not need the release timer. Keeping this fixture timer-free
// also makes the tests independent of global ORT logger initialization order.
struct GuardFixture {
  HtpPowerConfigManager manager;
  Ort::Logger logger = MakeNullLogger();
  QNN_INTERFACE_VER_TYPE qnn_interface = StubHtpPerfInterface::MakeInterface();

  GuardFixture() { manager.Init(qnn_interface); }
};

}  // namespace

// A balanced RUN_START / RUN_DONE pair leaves inflight_run_count_ at 0, so a
// following TIMEOUT relaxes the HTP (fires setPowerConfig). This is the healthy
// baseline the leak breaks.
TEST(QnnUnit_HtpPowerConfigManagerTest, SetState_BalancedRun_TimeoutRelaxesHtp) {
  ResetStubCounters reset;
  ManagerFixture fx;
  HtpPerfConfig_t config = MakeBurstConfig();

  fx.manager.SetState(GraphState::RUN_START, config, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);

  EXPECT_GT(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0)
      << "With inflight_run_count_ back at 0 the TIMEOUT relax must fire.";
}

TEST(QnnUnit_HtpPowerStateGuardTest, NullManager_PrePostAndDestructorAreNoOps) {
  const auto logger = MakeNullLogger();
  qnn::power::HtpPerfConfig_t config = MakeBurstConfig();
  for (bool call_post : {false, true}) {
    qnn::HtpPowerStateGuard guard(nullptr, true, GraphState::RUN_START, GraphState::RUN_DONE, config, logger);
    EXPECT_TRUE(guard.SetPreRunHtpPerfStatus().IsOK());
    if (call_post) {
      EXPECT_TRUE(guard.SetPostRunHtpPerf().IsOK());
    }
  }
}

TEST(QnnUnit_HtpPowerStateGuardTest, InvalidPowerId_DoesNotVoteOrLeakInFlightState) {
  ResetStubCounters reset;
  ManagerFixture fx;
  const auto config = MakeBurstConfig();
  fx.manager.SetState(GraphState::RUN_START, config, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);
  const auto before = StubHtpPerfInterface::set_power_config_calls;
  for (bool call_post : {false, true}) {
    qnn::HtpPowerStateGuard guard(&fx.manager, false, GraphState::RUN_START, GraphState::RUN_DONE, config, fx.logger);
    EXPECT_TRUE(guard.SetPreRunHtpPerfStatus().IsOK());
    if (call_post) {
      EXPECT_TRUE(guard.SetPostRunHtpPerf().IsOK());
    }
  }
  EXPECT_EQ(StubHtpPerfInterface::set_power_config_calls, before);
  EXPECT_GT(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0);
}

// The leak scenario: a RUN_START increments the count, but its paired RUN_DONE
// never runs (e.g. the pre-run setter failed and — before the qnn_model.cc fix —
// the scope guard did not issue RUN_DONE). The count stays at 1, so a TIMEOUT
// finds count != 0 and SKIPS the relax, leaving the HTP pinned boosted for the
// rest of the session. Draining the leaked start with a RUN_DONE then reopens
// the relax path — proving the gate was the count, not some other state.
TEST(QnnUnit_HtpPowerConfigManagerTest, SetState_LeakedRunStart_TimeoutSkipsRelaxUntilDrained) {
  ResetStubCounters reset;
  ManagerFixture fx;
  HtpPerfConfig_t config = MakeBurstConfig();

  // Leaked start, no paired done: count == 1.
  fx.manager.SetState(GraphState::RUN_START, config, fx.logger);

  EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0)
      << "A leaked inflight_run_count_ must gate the TIMEOUT relax (count != 0).";

  // Drain the leaked start; count returns to 0 and the relax path reopens.
  fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);

  EXPECT_GT(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0)
      << "Once the leaked count drains to 0 the TIMEOUT relax must fire again.";
}

// RUN_DONE clamps the counter at 0: an unpaired done (e.g. the qnn_model.cc
// scope guard firing after a RUN_START that was rejected before it incremented)
// can never drive the count negative. If it did, it would take extra RUN_STARTs
// to climb back to 0 and the next TIMEOUT would wrongly skip the relax. Two
// unpaired dones followed by a relaxing TIMEOUT proves the clamp holds.
TEST(QnnUnit_HtpPowerConfigManagerTest, SetState_UnpairedRunDone_ClampsAndStillRelaxes) {
  ResetStubCounters reset;
  ManagerFixture fx;
  HtpPerfConfig_t config = MakeBurstConfig();

  fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);

  EXPECT_GT(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0)
      << "Clamped-at-0 counter must let the TIMEOUT relax fire.";
}

// Concurrent runs across graphs sharing one manager accumulate the count, and
// the TIMEOUT relax stays gated until the LAST run finishes. This is the core
// invariant the counter exists for: a still-running graph must not be dropped
// to the idle vote mid-computation.
TEST(QnnUnit_HtpPowerConfigManagerTest, SetState_ConcurrentRuns_RelaxGatedUntilLastDone) {
  ResetStubCounters reset;
  ManagerFixture fx;
  HtpPerfConfig_t config_a = MakeBurstConfig(/*client_id=*/1);
  HtpPerfConfig_t config_b = MakeBurstConfig(/*client_id=*/2);

  // Two concurrent starts: count == 2.
  fx.manager.SetState(GraphState::RUN_START, config_a, fx.logger);
  fx.manager.SetState(GraphState::RUN_START, config_b, fx.logger);

  // First done drops count to 1; TIMEOUT must still skip the relax.
  fx.manager.SetState(GraphState::RUN_DONE, config_a, fx.logger);
  EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0)
      << "A still-in-flight concurrent run must keep the relax gated.";

  // Last done drops count to 0; TIMEOUT now relaxes.
  fx.manager.SetState(GraphState::RUN_DONE, config_b, fx.logger);
  EXPECT_GT(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0)
      << "Once the last concurrent run finishes the TIMEOUT relax must fire.";
}

TEST(QnnUnit_HtpPowerStateGuardTest, InvalidPowerConfigIsNoOp) {
  ResetStubCounters reset;
  GuardFixture fx;
  HtpPerfConfig_t config = MakeHighPerformanceConfig();

  {
    qnn::HtpPowerStateGuard guard(&fx.manager, /*valid_power_config_id=*/false,
                                  GraphState::INIT_START, GraphState::INIT_DONE,
                                  config, fx.logger);
    EXPECT_TRUE(guard.SetPreRunHtpPerfStatus().IsOK());
    EXPECT_TRUE(guard.SetPostRunHtpPerf().IsOK());
  }

  EXPECT_EQ(StubHtpPerfInterface::get_infrastructure_calls, 0);
  EXPECT_EQ(StubHtpPerfInterface::set_power_config_calls, 0);
}

TEST(QnnUnit_HtpPowerStateGuardTest, SuccessfulPostRunPreventsDestructorRetry) {
  ResetStubCounters reset;
  GuardFixture fx;
  HtpPerfConfig_t config = MakeHighPerformanceConfig();
  int calls_after_post_run = 0;

  {
    qnn::HtpPowerStateGuard guard(&fx.manager, /*valid_power_config_id=*/true,
                                  GraphState::INIT_START, GraphState::INIT_DONE,
                                  config, fx.logger);
    ASSERT_TRUE(guard.SetPreRunHtpPerfStatus().IsOK());
    ASSERT_TRUE(guard.SetPostRunHtpPerf().IsOK());
    calls_after_post_run = StubHtpPerfInterface::get_infrastructure_calls;
  }

  EXPECT_EQ(calls_after_post_run, 2);
  EXPECT_EQ(StubHtpPerfInterface::get_infrastructure_calls, calls_after_post_run);
}

TEST(QnnUnit_HtpPowerStateGuardTest, EarlyReturnWithoutPostRunRelaxesHtpOnce) {
  ResetStubCounters reset;
  GuardFixture fx;
  HtpPerfConfig_t config = MakeHighPerformanceConfig();

  auto start_and_return = [&]() {
    qnn::HtpPowerStateGuard guard(&fx.manager, /*valid_power_config_id=*/true,
                                  GraphState::RUN_START, GraphState::RUN_DONE,
                                  config, fx.logger);
    return guard.SetPreRunHtpPerfStatus().IsOK();
  };

  ASSERT_TRUE(start_and_return());

  // One start and one destructor-driven done; no explicit post-run call.
  EXPECT_EQ(StubHtpPerfInterface::get_infrastructure_calls, 2);
  EXPECT_EQ(StubHtpPerfInterface::set_power_config_calls, 2);
  const auto calls = StubHtpPerfInterface::CallsSnapshot();
  ASSERT_EQ(calls.size(), 2u);
  const auto* idle = StubHtpPerfInterface::FindDcvs(calls.back());
  ASSERT_NE(idle, nullptr);
  EXPECT_EQ(calls.back().id, config.htp_power_config_client_id);
  EXPECT_EQ(idle->contextId, config.htp_power_config_client_id);
  EXPECT_EQ(idle->powerMode, QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE);
  ExpectIdleVote(*idle);
}

TEST(QnnUnit_HtpPowerStateGuardTest, ScopeExitKeepsTimeoutGatedUntilLastRunCompletes) {
  ResetStubCounters reset;
  ManagerFixture fx;
  HtpPerfConfig_t burst_config = MakeBurstConfig(/*client_id=*/2);
  HtpPerfConfig_t config = MakeHighPerformanceConfig();

  {
    qnn::HtpPowerStateGuard active_guard(&fx.manager, /*valid_power_config_id=*/true,
                                         GraphState::RUN_START, GraphState::RUN_DONE,
                                         burst_config, fx.logger);
    ASSERT_TRUE(active_guard.SetPreRunHtpPerfStatus().IsOK());

    {
      qnn::HtpPowerStateGuard guard(&fx.manager, /*valid_power_config_id=*/true,
                                    GraphState::RUN_START, GraphState::RUN_DONE,
                                    config, fx.logger);
      ASSERT_TRUE(guard.SetPreRunHtpPerfStatus().IsOK());
      EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0);
    }

    // The first guard cleaned up, but the burst operation is still active.
    EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0);
  }

  // Both guards completed through RAII; drive TIMEOUT without waiting on a timer.
  EXPECT_GT(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0);
}

TEST(QnnUnit_HtpPowerStateGuardTest, FailedPostRunIsRetriedByDestructor) {
  ResetStubCounters reset;
  GuardFixture fx;
  HtpPerfConfig_t config = MakeHighPerformanceConfig();

  {
    qnn::HtpPowerStateGuard guard(&fx.manager, /*valid_power_config_id=*/true,
                                  GraphState::INIT_START, GraphState::INIT_DONE,
                                  config, fx.logger);
    ASSERT_TRUE(guard.SetPreRunHtpPerfStatus().IsOK());
    StubHtpPerfInterface::fail_get_infrastructure_on_call = 2;
    EXPECT_FALSE(guard.SetPostRunHtpPerf().IsOK());
    EXPECT_EQ(StubHtpPerfInterface::get_infrastructure_calls, 2);
  }

  EXPECT_EQ(StubHtpPerfInterface::get_infrastructure_calls, 3);
  EXPECT_EQ(StubHtpPerfInterface::set_power_config_calls, 2);
}

// ---------------------------------------------------------------------------
// Idle vote per performance mode.
//
// Every mode x {INIT_DONE, RUN_DONE, TIMEOUT} is checked against an expected table
// written out here rather than derived from the production helper, so a change to
// the mapping has to be made in both places on purpose.
//
//   burst / sustained_high_performance: INIT_DONE applies the idle vote immediately;
//     RUN_DONE casts no vote (the release timer owns it) and the following TIMEOUT
//     applies the idle vote.
//   default: never votes.
//   every other mode: idle vote at the end of the run / compile.
//
// The idle vote is the same for every mode that votes: all corners
// DCVS_VOLTAGE_CORNER_DISABLE (no corner requirement), see ExpectIdleVote.
//
// TIMEOUT is always delivered with the sustained mode (as TimerCallback does), so it
// only releases ids that hold a burst/sustained vote. For every other mode the TIMEOUT
// case therefore checks the RUN_DONE vote and that the timeout adds nothing.
// ---------------------------------------------------------------------------
namespace {

enum class IdleVote { kNone,
                      kIdle };

struct ModeExpectation {
  HtpPerformanceMode mode;
  const char* name;
  bool deferred_to_timer;  // RUN_DONE casts no vote; TIMEOUT applies the idle vote.
  IdleVote idle_vote;      // Vote applied on INIT_DONE / RUN_DONE (or on TIMEOUT if deferred).
};

constexpr ModeExpectation kModeExpectations[] = {
    {HtpPerformanceMode::kHtpDefault, "Default", false, IdleVote::kNone},
    {HtpPerformanceMode::kHtpSustainedHighPerformance, "SustainedHighPerformance", true, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpBurst, "Burst", true, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpHighPerformance, "HighPerformance", false, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpPowerSaver, "PowerSaver", false, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpLowPowerSaver, "LowPowerSaver", false, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpHighPowerSaver, "HighPowerSaver", false, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpLowBalanced, "LowBalanced", false, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpBalanced, "Balanced", false, IdleVote::kIdle},
    {HtpPerformanceMode::kHtpExtremePowerSaver, "ExtremePowerSaver", false, IdleVote::kIdle},
};

const ModeExpectation& ExpectationFor(HtpPerformanceMode mode) {
  return *std::find_if(std::begin(kModeExpectations), std::end(kModeExpectations),
                       [mode](const ModeExpectation& e) { return e.mode == mode; });
}

// Expects exactly one recorded idle vote for `id` matching `vote`, or no calls at all
// for IdleVote::kNone.
void ExpectSingleIdleVote(const std::vector<StubHtpPerfInterface::Call>& calls, uint32_t id, IdleVote vote) {
  if (vote == IdleVote::kNone) {
    EXPECT_TRUE(calls.empty());
    return;
  }
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].id, id);
  // RPC settings are unchanged from the cached values, so the DCVS config is the only one.
  EXPECT_EQ(calls[0].cfgs.size(), 1u);
  const auto* dcvs = StubHtpPerfInterface::FindDcvs(calls[0]);
  ASSERT_NE(dcvs, nullptr);
  EXPECT_EQ(dcvs->contextId, id);
  EXPECT_EQ(dcvs->powerMode, QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE);
  ExpectIdleVote(*dcvs);
}

class HtpIdleVoteModeTest
    : public ::testing::TestWithParam<std::tuple<HtpPerformanceMode, GraphState>> {};

}  // namespace

TEST_P(HtpIdleVoteModeTest, AppliesExpectedIdleVote) {
  constexpr uint32_t kId = 7;
  const HtpPerformanceMode mode = std::get<0>(GetParam());
  const GraphState phase = std::get<1>(GetParam());
  const ModeExpectation& expected = ExpectationFor(mode);

  ResetStubCounters reset;
  ManagerFixture fx;
  HtpPerfConfig_t config{};
  config.htp_power_config_client_id = kId;
  config.perf_mode = mode;

  switch (phase) {
    case GraphState::INIT_DONE:
      fx.manager.SetState(GraphState::INIT_DONE, config, fx.logger);
      ExpectSingleIdleVote(StubHtpPerfInterface::CallsSnapshot(), kId, expected.idle_vote);
      break;
    case GraphState::RUN_DONE:
      fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);
      ExpectSingleIdleVote(StubHtpPerfInterface::CallsSnapshot(), kId,
                           expected.deferred_to_timer ? IdleVote::kNone : expected.idle_vote);
      break;
    case GraphState::TIMEOUT:
      fx.manager.SetState(GraphState::RUN_DONE, config, fx.logger);
      ExpectSingleIdleVote(StubHtpPerfInterface::CallsSnapshot(), kId,
                           expected.deferred_to_timer ? IdleVote::kNone : expected.idle_vote);
      ClearRecordedCalls();
      EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), expected.deferred_to_timer ? 1 : 0);
      ExpectSingleIdleVote(StubHtpPerfInterface::CallsSnapshot(), kId,
                           expected.deferred_to_timer ? IdleVote::kIdle : IdleVote::kNone);
      break;
    default:
      FAIL() << "Unexpected phase";
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllModes, HtpIdleVoteModeTest,
    ::testing::Combine(
        ::testing::Values(HtpPerformanceMode::kHtpDefault,
                          HtpPerformanceMode::kHtpSustainedHighPerformance,
                          HtpPerformanceMode::kHtpBurst,
                          HtpPerformanceMode::kHtpHighPerformance,
                          HtpPerformanceMode::kHtpPowerSaver,
                          HtpPerformanceMode::kHtpLowPowerSaver,
                          HtpPerformanceMode::kHtpHighPowerSaver,
                          HtpPerformanceMode::kHtpLowBalanced,
                          HtpPerformanceMode::kHtpBalanced,
                          HtpPerformanceMode::kHtpExtremePowerSaver),
        ::testing::Values(GraphState::INIT_DONE, GraphState::RUN_DONE, GraphState::TIMEOUT)),
    [](const ::testing::TestParamInfo<HtpIdleVoteModeTest::ParamType>& info) {
      const GraphState state = std::get<1>(info.param);
      const char* phase = state == GraphState::INIT_DONE  ? "InitDone"
                          : state == GraphState::RUN_DONE ? "RunDone"
                                                          : "Timeout";
      return std::string(ExpectationFor(std::get<0>(info.param)).name) + "_" + phase;
    });

// One timeout releases every id that holds a burst vote, not only the timer's own id,
// and a second timeout finds nothing left to release.
TEST(QnnUnit_HtpPowerConfigManagerTest, Timeout_ReleasesAllBoostedIds) {
  ResetStubCounters reset;
  ManagerFixture fx;

  for (uint32_t id : {1u, 2u, 3u}) {
    BoostId(fx.manager, fx.logger, id);
  }
  ClearRecordedCalls();

  EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 3);
  std::set<uint32_t> released;
  for (const auto& call : StubHtpPerfInterface::CallsSnapshot()) {
    EXPECT_TRUE(IsIdleVote(call));
    released.insert(call.id);
  }
  EXPECT_EQ(released, (std::set<uint32_t>{1, 2, 3}));

  EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 0);
}

// An id that moved to an intentional power-saver vote is no longer boosted, so the
// timeout must leave its low vote alone and release only the id still boosted.
TEST(QnnUnit_HtpPowerConfigManagerTest, Timeout_SkipsIdMovedToPowerSaver) {
  ResetStubCounters reset;
  ManagerFixture fx;

  BoostId(fx.manager, fx.logger, 1);
  BoostId(fx.manager, fx.logger, 2);

  HtpPerfConfig_t saver{};
  saver.htp_power_config_client_id = 2;
  saver.perf_mode = HtpPerformanceMode::kHtpPowerSaver;
  fx.manager.SetState(GraphState::RUN_START, saver, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, saver, fx.logger);
  ClearRecordedCalls();

  EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 1);
  const auto calls = StubHtpPerfInterface::CallsSnapshot();
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].id, 1u);
  EXPECT_TRUE(IsIdleVote(calls[0]));
}

// INIT_DONE releases its own id immediately and must re-arm the shared timer, which
// INIT_START may have aborted, so another session's boost is still released.
TEST(QnnUnit_HtpPowerConfigManagerTest, InitDone_ReleasesOwnIdAndRearmsForOthers) {
  ResetStubCounters reset;
  ManagerFixture fx;

  BoostId(fx.manager, fx.logger, 2);

  HtpPerfConfig_t init_config = MakeBurstConfig(/*client_id=*/1);
  fx.manager.SetState(GraphState::INIT_START, init_config, fx.logger);
  fx.manager.SetState(GraphState::INIT_DONE, init_config, fx.logger);

  // The own id is released right away.
  bool own_released = false;
  for (const auto& call : StubHtpPerfInterface::CallsSnapshot()) {
    own_released = own_released || (call.id == 1 && IsIdleVote(call));
  }
  EXPECT_TRUE(own_released);

  // Without a re-arm the abort strands id 2 and no call for it ever arrives.
  EXPECT_TRUE(WaitForIdleVoteForId(2)) << "Release timer was not re-armed for the other session's boost.";
}

// Stuck-boost regression: a session using a non-boost mode aborts the shared timer on
// its START; its DONE must re-arm the timer so another session's boost is released.
TEST(QnnUnit_HtpPowerConfigManagerTest, NonBoostDone_RearmsTimerForOtherSessionsBoost) {
  ResetStubCounters reset;
  ManagerFixture fx;

  HtpPerfConfig_t sustained = MakeBurstConfig(/*client_id=*/2);
  sustained.perf_mode = HtpPerformanceMode::kHtpSustainedHighPerformance;
  fx.manager.SetState(GraphState::RUN_START, sustained, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, sustained, fx.logger);

  HtpPerfConfig_t balanced{};
  balanced.htp_power_config_client_id = 1;
  balanced.perf_mode = HtpPerformanceMode::kHtpBalanced;
  fx.manager.SetState(GraphState::RUN_START, balanced, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, balanced, fx.logger);
  ClearRecordedCalls();

  EXPECT_TRUE(WaitForIdleVoteForId(2)) << "Release timer was not re-armed for the other session's boost.";
}

// ReleaseVote casts the idle vote for the id, drops it from the boosted set so a
// later timeout leaves it alone, and stages no RPC change.
TEST(QnnUnit_HtpPowerConfigManagerTest, ReleaseVote_AppliesIdleVoteAndDropsBoostedId) {
  ResetStubCounters reset;
  ManagerFixture fx;

  BoostId(fx.manager, fx.logger, 1);
  BoostId(fx.manager, fx.logger, 2);
  ClearRecordedCalls();

  fx.manager.ReleaseVote(1, fx.logger);
  auto calls = StubHtpPerfInterface::CallsSnapshot();
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].id, 1u);
  EXPECT_EQ(calls[0].cfgs.size(), 1u);
  const auto* dcvs = StubHtpPerfInterface::FindDcvs(calls[0]);
  ASSERT_NE(dcvs, nullptr);
  ExpectIdleVote(*dcvs);

  ClearRecordedCalls();
  EXPECT_EQ(FireTimeoutRelaxCalls(fx.manager, fx.logger), 1);
  calls = StubHtpPerfInterface::CallsSnapshot();
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].id, 2u);
}

// Stuck-boost regression: kHtpDefault casts no vote, so a default-mode run on an id
// that still holds a burst vote must keep the id tracked and the timer must release it.
TEST(QnnUnit_HtpPowerConfigManagerTest, DefaultRun_KeepsStandingBoostTrackedForRelease) {
  ResetStubCounters reset;
  ManagerFixture fx;

  BoostId(fx.manager, fx.logger, 1);

  HtpPerfConfig_t default_config{};
  default_config.htp_power_config_client_id = 1;
  default_config.perf_mode = HtpPerformanceMode::kHtpDefault;
  fx.manager.SetState(GraphState::RUN_START, default_config, fx.logger);
  fx.manager.SetState(GraphState::RUN_DONE, default_config, fx.logger);
  ClearRecordedCalls();

  EXPECT_TRUE(WaitForIdleVoteForId(1)) << "Default-mode run dropped the standing burst vote from the release set.";
}

// A Launch() that arrives while the callback runs is queued, not dropped: the timer
// fires again, and the callback sees RelaunchQueued() so it can defer its release.
TEST(QnnUnit_HtpPowerTimerTest, LaunchDuringCallback_QueuesRelaunch) {
  struct CallbackState {
    qnn::power::Timer* timer = nullptr;
    std::mutex mtx;
    std::condition_variable cv;
    int calls = 0;
    bool saw_queued = false;
  } state;

  qnn::power::Timer timer;
  state.timer = &timer;
  ASSERT_TRUE(timer.Initialize(
      [](void* arg) {
        auto* s = static_cast<CallbackState*>(arg);
        if (s->calls == 0) {
          EXPECT_TRUE(s->timer->Launch(std::chrono::milliseconds(10)));
          s->saw_queued = s->timer->RelaunchQueued();
        }
        std::lock_guard<std::mutex> lk(s->mtx);
        ++s->calls;
        s->cv.notify_all();
      },
      &state));

  ASSERT_TRUE(timer.Launch(std::chrono::milliseconds(10)));
  {
    std::unique_lock<std::mutex> lk(state.mtx);
    EXPECT_TRUE(state.cv.wait_for(lk, std::chrono::seconds(3), [&] { return state.calls >= 2; }))
        << "Launch during the callback was dropped; the timer did not fire again.";
  }
  EXPECT_TRUE(state.saw_queued);
  timer.DeInitialize();
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
