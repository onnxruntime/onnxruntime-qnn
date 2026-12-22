// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <thread>
#include <mutex>
#include <functional>
#include <condition_variable>
#include <atomic>
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {
namespace power {

class Timer {
 public:
  enum class threadState {
    IDLE,     // Timer is created
    LAUNCH,   // Timer starts counting down
    CALLING,  // Callback function is called
    DEINIT,   // Timer is deinit
    FAILED    // Timer thread failed to start
  };
  // constructor
  Timer() = default;
  // destructor
  ~Timer();

  template <class T_Rep, class T_Period>
  bool RemainingDuration(std::chrono::duration<T_Rep, T_Period>& duration) {
    std::unique_lock<std::mutex> lk(mtx_);
    if (thread_status_ == threadState::LAUNCH) {
      duration = std::chrono::duration_cast<std::chrono::duration<T_Rep, T_Period>>(end_time_ - std::chrono::steady_clock::now());
      return true;
    } else if (thread_status_ == threadState::CALLING || thread_status_ == threadState::IDLE) {
      duration = std::chrono::duration<T_Rep, T_Period>::zero();
      return true;
    } else {
      duration = std::chrono::duration<T_Rep, T_Period>::zero();
      return false;
    }
  }

  template <class T_Rep, class T_Period>
  bool Launch(const std::chrono::duration<T_Rep, T_Period>& timeoutVal) {
    std::unique_lock<std::mutex> lk(mtx_);
    // A launch during the callback is queued, so a re-arm racing a firing timeout is not lost.
    if (thread_status_ == threadState::CALLING) {
      end_time_ = std::chrono::steady_clock::now() + timeoutVal;
      is_relaunch_queued_ = true;
      return true;
    }
    if (thread_status_ != threadState::IDLE) {
      return false;
    }
    end_time_ = std::chrono::steady_clock::now() + timeoutVal;
    thread_status_ = threadState::LAUNCH;
    is_timer_launched_ = true;
    cv_.notify_all();
    return true;
  }

  bool Initialize(std::function<void(void*)> callbackFn, void* callbackArg);
  void DeInitialize();
  void AbortTimer();

  bool TimerInUse();

  // True if a countdown is pending: launched, or queued to relaunch after the running callback.
  bool IsArmed();

  // True if a launch arrived while the callback was running; the callback should defer to it.
  bool RelaunchQueued();

 private:
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(Timer);

  std::thread bkg_thread_;
  void BkgTimer();
  std::mutex mtx_;
  std::condition_variable cv_;
  std::function<void(void*)> timeout_fn_;
  void* timeout_arg_{nullptr};
  std::atomic<threadState> thread_status_{threadState::DEINIT};
  std::chrono::time_point<std::chrono::steady_clock> end_time_;
  std::atomic<bool> is_timer_stopped_ = false;
  std::atomic<bool> is_timer_deinit_ = false;
  std::atomic<bool> is_timer_launched_ = false;
  // Guarded by mtx_.
  bool is_relaunch_queued_ = false;
};

}  // namespace power
}  // namespace qnn
}  // namespace onnxruntime
