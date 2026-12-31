// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>

#include <filesystem>
#endif

#include "gsl/gsl"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/util/include/api_asserts.h"

#include "gtest/gtest.h"

#if defined(_WIN32)
#include <windows.h>  // GetModuleHandleW / GetProcAddress for QnnMockSSR.dll
#endif

#define ORT_MODEL_FOLDER ORT_TSTR("testdata/")

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

#if !defined(ORT_MINIMAL_BUILD) && !BUILD_QNN_EP_STATIC_LIB && \
    (defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__aarch64__))

namespace {

// Capture ORT log messages into a vector so tests can assert on which branch
// of BindQnnTensorMemoryToOrtValueMemory was taken at runtime (see
// onnxruntime/core/providers/qnn/builder/qnn_model.cc), and on WARNINGs that
// later PRs will emit.
using LogCapture = QnnTestLogCapture;

// Log substrings from BindQnnTensorMemoryToOrtValueMemory (one per bound tensor per Run).
constexpr std::string_view kLogSubstrMemHandle = "Setting Qnn_Tensor_t memHandle";
constexpr std::string_view kLogSubstrClientBuf = "Setting Qnn_Tensor_t clientBuf";

// One-shot WARNING emitted when QNN zero-copy binding falls back to clientBuf.
constexpr std::string_view kLogSubstrFallbackWarning =
    "QNN zero-copy memory binding was not used; falling back to clientBuf";

ProviderOptions MakeHtpOptions(bool enable_shared_memory = true) {
  ProviderOptions options;
#if defined(_WIN32)
  options["backend_path"] = "QnnHtp.dll";
  options["num_graph_prepare_threads"] = "1";
#else
  options["backend_path"] = "libQnnHtp.so";
#endif
  if (enable_shared_memory) {
    options["enable_htp_shared_memory_allocator"] = "1";
  }
  return options;
}

void RegisterQnnHtpSharedMemoryEp(RegisteredEpDeviceUniquePtr& registered_ep_device,
                                  Ort::SessionOptions& session_options,
                                  const ProviderOptions& options) {
  RegisterQnnEpLibrary(registered_ep_device, session_options, kQnnExecutionProvider, options);
}

bool IsRpcMemUnavailable(const Ort::Exception& exception) {
  return std::string_view(exception.what()).find("RPCMEM") != std::string_view::npos;
}

bool TryCreateHtpSession(const ORTCHAR_T* model_path,
                         Ort::SessionOptions& session_options,
                         Ort::Session& session) {
  try {
    session = Ort::Session{*ort_env, model_path, session_options};

    // Session creation degrades gracefully when RPCMEM is unavailable. Probe
    // one real allocation so device tests skip for that condition as well.
    Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
    Ort::Allocator allocator(session, info_shared);
    auto probe = allocator.GetAllocation(64);
    if (probe.get() == nullptr) {
      return false;
    }
    return true;
  } catch (const Ort::Exception& e) {
    if (IsRpcMemUnavailable(e)) {
      return false;
    }
    throw;
  }
}

}  // namespace

// Regression guard: output tensor uses MEMHANDLE (zero-copy) when allocated
// from QnnHtpShared. Tests that only check output correctness would still pass
// if the runtime silently fell back to copies.
TEST_F(QnnHTPBackendTests, htp_shared_memory_output_uses_memhandle_branch) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator shared_allocator(session, info_shared);

  const std::array<int64_t, 2> x_shape = {3, 2};
  const std::array<float, 6> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto input_data = shared_allocator.GetAllocation(x_values.size() * sizeof(float));
  auto output_data = shared_allocator.GetAllocation(x_values.size() * sizeof(float));
  ASSERT_NE(input_data.get(), nullptr);
  ASSERT_NE(output_data.get(), nullptr);
  memcpy(input_data.get(), x_values.data(), sizeof(float) * x_values.size());

  Ort::Value bound_x = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(input_data.get()),
                                                x_values.size(), x_shape.data(), x_shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(output_data.get()),
                                                x_values.size(), x_shape.data(), x_shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  // Dump the captured Qnn_Tensor_t binding messages on failure so a mismatch
  // is easy to diagnose (which of the bound I/O tensors took which branch).
  auto scoped_dump = gsl::finally([&]() {
    if (::testing::Test::HasFailure()) {
      std::lock_guard<std::mutex> g{capture.mutex};
      std::cerr << "--- captured tensor-binding log messages ---\n";
      for (const auto& m : capture.messages) {
        if (m.find("Qnn_Tensor_t") != std::string::npos) {
          std::cerr << "  " << m << "\n";
        }
      }
    }
  });

  EXPECT_GE(capture.CountContaining(kLogSubstrMemHandle), 1u)
      << "Expected MEMHANDLE branch for the output tensor.";
}

// Verifies input tensors also take the MEMHANDLE path when allocated from QnnHtpShared.
TEST_F(QnnHTPBackendTests, htp_shared_memory_input_uses_memhandle_branch) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator shared_allocator(session, info_shared);

  const std::array<int64_t, 2> x_shape = {3, 2};
  const std::array<float, 6> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto input_data = shared_allocator.GetAllocation(x_values.size() * sizeof(float));
  auto output_data = shared_allocator.GetAllocation(x_values.size() * sizeof(float));
  ASSERT_NE(input_data.get(), nullptr);
  ASSERT_NE(output_data.get(), nullptr);
  memcpy(input_data.get(), x_values.data(), sizeof(float) * x_values.size());

  Ort::Value bound_x = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(input_data.get()),
                                                x_values.size(), x_shape.data(), x_shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(output_data.get()),
                                                x_values.size(), x_shape.data(), x_shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  EXPECT_GE(capture.CountContaining(kLogSubstrMemHandle), 2u)
      << "Expected MEMHANDLE branch for every bound I/O tensor.";
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u)
      << "clientBuf/RAW branch should not be taken when I/O is shared memory.";
}

// Verifies a WARNING is emitted when the shared-memory option is set but the
// bound OrtValue is CPU-backed (fallback to per-frame copy).
TEST_F(QnnHTPBackendTests, htp_shared_memory_silent_fallback_warning) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();  // opt-in requested...

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  // ...but bind CPU-backed OrtValues. Runtime should log a WARNING that
  // zero-copy was requested but could not be honored for this tensor.
  Ort::MemoryInfo info_cpu("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  const std::array<int64_t, 2> x_shape = {3, 2};
  std::array<float, 6> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::array<float, 6> y_values{};

  Ort::Value bound_x = Ort::Value::CreateTensor(info_cpu, x_values.data(), x_values.size(),
                                                x_shape.data(), x_shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(info_cpu, y_values.data(), y_values.size(),
                                                x_shape.data(), x_shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  EXPECT_GT(capture.CountContaining(kLogSubstrFallbackWarning), 0u)
      << "Expected WARNING containing \"" << kLogSubstrFallbackWarning
      << "\" when zero-copy is requested but a bound OrtValue is CPU-backed.";
  EXPECT_GT(capture.CountContaining(kLogSubstrClientBuf), 0u)
      << "Expected RAW/clientBuf branch to have been taken (this is the fallback).";
}

// Verifies OrtApi::CreateSharedAllocator returns an RPCMEM-backed allocator
// before any session exists, and that inference from a factory-allocated OrtValue
// takes the MEMHANDLE branch.
TEST_F(QnnHTPBackendTests, htp_shared_memory_factory_allocator_pre_session) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);
  ASSERT_NE(registered_ep_device.get(), nullptr);

  // BEFORE any session: create the shared allocator via the factory path.
  // Requires host_accessible_memory_info to be advertised at library-load
  // time (not deferred to session creation). If not available, returns
  // INVALID_ARGUMENT.
  OrtAllocator* factory_allocator = nullptr;
  Ort::ThrowOnError(Ort::GetApi().CreateSharedAllocator(*ort_env,
                                                        registered_ep_device.get(),
                                                        OrtDeviceMemoryType_HOST_ACCESSIBLE,
                                                        OrtDeviceAllocator,
                                                        /*allocator_options*/ nullptr,
                                                        &factory_allocator));
  ASSERT_NE(factory_allocator, nullptr);
  auto release_shared = gsl::finally([&]() {
    Ort::ThrowOnError(Ort::GetApi().ReleaseSharedAllocator(*ort_env,
                                                           registered_ep_device.get(),
                                                           OrtDeviceMemoryType_HOST_ACCESSIBLE));
  });

  // Allocate an OrtValue backed by the factory allocator BEFORE creating a session.
  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  const std::array<int64_t, 2> x_shape = {3, 2};
  const std::array<float, 6> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

  void* input_ptr = nullptr;
  void* output_ptr = nullptr;
  auto free_bufs = gsl::finally([&]() {
    factory_allocator->Free(factory_allocator, input_ptr);
    factory_allocator->Free(factory_allocator, output_ptr);
  });
  try {
    input_ptr = factory_allocator->Alloc(factory_allocator, x_values.size() * sizeof(float));
    output_ptr = factory_allocator->Alloc(factory_allocator, x_values.size() * sizeof(float));
  } catch (const Ort::Exception& e) {
    if (IsRpcMemUnavailable(e)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }
    throw;
  }
  ASSERT_NE(input_ptr, nullptr);
  ASSERT_NE(output_ptr, nullptr);
  memcpy(input_ptr, x_values.data(), sizeof(float) * x_values.size());

  Ort::Value bound_x = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(input_ptr),
                                                x_values.size(), x_shape.data(), x_shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(output_ptr),
                                                x_values.size(), x_shape.data(), x_shape.size());

  Ort::Session session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", so};
  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  EXPECT_GE(capture.CountContaining(kLogSubstrMemHandle), 2u)
      << "Expected MEMHANDLE for both I/O tensors when using a factory-created shared allocator.";
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u)
      << "No clientBuf/RAW path expected when all I/O is shared memory.";
}

// Verifies OrtApi::GetSharedAllocator returns the auto-registered shared allocator
// without any session having been created.
TEST_F(QnnHTPBackendTests, htp_shared_memory_env_auto_register) {
  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);
  // env-level shared allocator is advertised at library-load time, independent
  // of session-level options.

  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  // GetSharedAllocator matches on OrtMemoryInfo::device (type+mem_type+vendor+device_id)
  // AND OrtMemoryInfo::mem_type. Get the exact memory info the factory registered for
  // HOST_ACCESSIBLE memory so the lookup hits the right entry.
  const OrtMemoryInfo* host_accessible_mem_info = Ort::GetApi().EpDevice_MemoryInfo(
      registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
  ASSERT_NE(host_accessible_mem_info, nullptr)
      << "QNN NPU must advertise HOST_ACCESSIBLE memory independently of RPCMEM availability.";

  OrtAllocator* env_allocator = nullptr;
  Ort::ThrowOnError(Ort::GetApi().GetSharedAllocator(*ort_env, host_accessible_mem_info, &env_allocator));
  EXPECT_NE(env_allocator, nullptr)
      << "ORT Core should auto-register a shared allocator when "
         "QnnEpFactory::GetSupportedDevices advertises host_accessible_memory_info.";
}

// Exercises the same Env::CopyTensors API used by onnxruntime_perf_test when
// it fills tensors allocated by the plugin EP's environment-level allocator.
TEST_F(QnnHTPBackendTests, env_copy_tensors_between_cpu_and_qnn_shared_memory) {
  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);
  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  const OrtMemoryInfo* host_accessible_mem_info = Ort::GetApi().EpDevice_MemoryInfo(
      registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
  ASSERT_NE(host_accessible_mem_info, nullptr);

  OrtAllocator* env_allocator = nullptr;
  Ort::ThrowOnError(Ort::GetApi().GetSharedAllocator(*ort_env, host_accessible_mem_info, &env_allocator));
  ASSERT_NE(env_allocator, nullptr);

  const std::array<int64_t, 2> shape = {2, 3};
  std::array<float, 6> input = {1.0f, -2.0f, 3.5f, 4.0f, 0.0f, 6.25f};
  std::array<float, 6> output{};
  Ort::MemoryInfo cpu_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value cpu_source = Ort::Value::CreateTensor<float>(
      cpu_info, input.data(), input.size(), shape.data(), shape.size());
  Ort::Value cpu_destination = Ort::Value::CreateTensor<float>(
      cpu_info, output.data(), output.size(), shape.data(), shape.size());

  Ort::Value shared_tensor{nullptr};
  try {
    shared_tensor = Ort::Value::CreateTensor<float>(env_allocator, shape.data(), shape.size());
  } catch (const Ort::Exception& e) {
    if (IsRpcMemUnavailable(e)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }
    throw;
  }

  ASSERT_ORTSTATUS_OK(ort_env->CopyTensor(cpu_source, shared_tensor, nullptr));
  ASSERT_ORTSTATUS_OK(ort_env->CopyTensor(shared_tensor, cpu_destination, nullptr));

  EXPECT_EQ(output, input);
}

// The environment allocator and its RPCMEM library are factory-owned and may
// span multiple QNN sessions. Destroying either session must not invalidate the
// allocator or buffers still used by the other session.
TEST_F(QnnHTPBackendTests, env_allocator_survives_multiple_session_lifetimes) {
  ProviderOptions options = MakeHtpOptions();
  Ort::SessionOptions so;

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  const OrtMemoryInfo* host_accessible_mem_info = Ort::GetApi().EpDevice_MemoryInfo(
      registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
  ASSERT_NE(host_accessible_mem_info, nullptr);

  OrtAllocator* env_allocator = nullptr;
  Ort::ThrowOnError(Ort::GetApi().GetSharedAllocator(*ort_env, host_accessible_mem_info, &env_allocator));
  ASSERT_NE(env_allocator, nullptr);

  Ort::Session session_a{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session_a)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::Session session_b{nullptr};
  ASSERT_TRUE(TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session_b));

  constexpr size_t kElementCount = 6;
  const std::array<int64_t, 2> shape = {3, 2};
  const std::array<float, kElementCount> input = {1, 2, 3, 4, 5, 6};
  const std::array<float, kElementCount> expected = {1, 4, 9, 16, 25, 36};
  const size_t byte_count = input.size() * sizeof(float);

  void* input_data = env_allocator->Alloc(env_allocator, byte_count);
  void* output_data = env_allocator->Alloc(env_allocator, byte_count);
  ASSERT_NE(input_data, nullptr);
  ASSERT_NE(output_data, nullptr);
  auto free_buffers = gsl::finally([&]() {
    env_allocator->Free(env_allocator, input_data);
    env_allocator->Free(env_allocator, output_data);
  });
  memcpy(input_data, input.data(), byte_count);

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Value bound_x = Ort::Value::CreateTensor(
      info_shared, static_cast<float*>(input_data), input.size(), shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(
      info_shared, static_cast<float*>(output_data), input.size(), shape.data(), shape.size());

  auto run_and_verify = [&](Ort::Session& session) {
    Ort::IoBinding binding(session);
    binding.BindInput("X", bound_x);
    binding.BindOutput("Y", bound_y);
    session.Run(Ort::RunOptions{}, binding);
    const auto* actual = static_cast<const float*>(output_data);
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], 0.5f) << " at index " << i;
    }
  };

  run_and_verify(session_a);
  run_and_verify(session_b);

  session_a = Ort::Session{nullptr};
  run_and_verify(session_b);
  session_b = Ort::Session{nullptr};

  // The factory and environment allocator outlive both sessions.
  void* post_session_allocation = env_allocator->Alloc(env_allocator, 64);
  ASSERT_NE(post_session_allocation, nullptr);
  env_allocator->Free(env_allocator, post_session_allocation);
}

// Regression test for #859. ORT Core 1.30 asks an EP for every allocator
// advertised by its factory. After one shared-memory session, a later session
// that does not opt in must still return a valid allocator for the advertised
// HOST_ACCESSIBLE memory instead of returning nullptr during initialization.
// The later session must not silently enable QNN memhandle binding: that policy
// remains session-specific, so its CPU-backed I/O uses clientBuf.
TEST_F(QnnHTPBackendTests, shared_session_followed_by_plain_session_uses_clientbuf) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);

  Ort::SessionOptions shared_so;
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, shared_so, MakeHtpOptions());

  Ort::Session shared_session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", shared_so, shared_session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  LogCapture plain_capture;
  Ort::SessionOptions plain_so;
  plain_so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  AttachQnnTestLogCapture(plain_so, plain_capture);
  plain_so.AppendExecutionProvider_V2(
      *ort_env,
      {Ort::ConstEpDevice(registered_ep_device.get())},
      MakeHtpOptions(/*enable_shared_memory*/ false));

  // On the broken ORT 1.30 path this session initialization dereferences the
  // nullptr allocator returned by the EP and terminates the process.
  Ort::Session plain_session{nullptr};
  ASSERT_NO_THROW((plain_session = Ort::Session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", plain_so}));

  const std::array<int64_t, 2> shape = {3, 2};
  std::array<float, 6> input = {1, 2, 3, 4, 5, 6};
  std::array<float, 6> output{};
  const std::array<float, 6> expected = {1, 4, 9, 16, 25, 36};
  Ort::MemoryInfo cpu_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  Ort::Value bound_x = Ort::Value::CreateTensor(
      cpu_info, input.data(), input.size(), shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(
      cpu_info, output.data(), output.size(), shape.data(), shape.size());

  const auto run_plain_session = [&]() {
    output.fill(0.0f);
    Ort::IoBinding binding(plain_session);
    binding.BindInput("X", bound_x);
    binding.BindOutput("Y", bound_y);
    ASSERT_NO_THROW(plain_session.Run(Ort::RunOptions{}, binding));
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(output[i], expected[i], 0.5f) << " at index " << i;
    }
  };

  run_plain_session();

  // Releasing the opted-in session must not invalidate the later plain
  // session or change its allocator/binding policy.
  shared_session = Ort::Session{nullptr};
  run_plain_session();

  EXPECT_GE(plain_capture.CountContaining(kLogSubstrClientBuf), 4u);
  EXPECT_EQ(plain_capture.CountContaining(kLogSubstrMemHandle), 0u);
}

// Releasing the environment's allocator registration must not invalidate an
// allocator already retained by a live session.
TEST_F(QnnHTPBackendTests, session_allocator_survives_env_allocator_release) {
  ProviderOptions options = MakeHtpOptions();
  Ort::SessionOptions so;

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator session_allocator(session, info_shared);

  Ort::ThrowOnError(Ort::GetApi().ReleaseSharedAllocator(
      *ort_env, registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE));

  const std::array<int64_t, 2> shape = {3, 2};
  const std::array<float, 6> input = {1, 2, 3, 4, 5, 6};
  const std::array<float, 6> expected = {1, 4, 9, 16, 25, 36};
  auto input_data = session_allocator.GetAllocation(input.size() * sizeof(float));
  auto output_data = session_allocator.GetAllocation(input.size() * sizeof(float));
  ASSERT_NE(input_data.get(), nullptr);
  ASSERT_NE(output_data.get(), nullptr);
  memcpy(input_data.get(), input.data(), input.size() * sizeof(float));

  Ort::Value bound_x = Ort::Value::CreateTensor(
      info_shared, static_cast<float*>(input_data.get()), input.size(), shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(
      info_shared, static_cast<float*>(output_data.get()), input.size(), shape.data(), shape.size());
  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  const auto* actual = static_cast<const float*>(output_data.get());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 0.5f) << " at index " << i;
  }
}

// A shared OrtValue may be created from the env-level allocator even when the
// session does not opt in to zero-copy. In that case, use clientBuf instead of
// trying to register a QNN memHandle with an allocator type of NONE.
TEST_F(QnnHTPBackendTests, shared_ortvalue_without_session_allocator_falls_back_to_clientbuf) {
  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);

  LogCapture capture;
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  const OrtMemoryInfo* host_accessible_mem_info = Ort::GetApi().EpDevice_MemoryInfo(
      registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
  if (host_accessible_mem_info == nullptr) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  OrtAllocator* env_allocator = nullptr;
  Ort::ThrowOnError(Ort::GetApi().GetSharedAllocator(*ort_env, host_accessible_mem_info, &env_allocator));
  ASSERT_NE(env_allocator, nullptr);

  const std::vector<int64_t> shape = {1, 3, 2};
  const std::vector<float> input_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [shape, input_values](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input0", TestInputDef<float>(shape, false, input_values));
    MakeTestInput<float>(builder, "input1", TestInputDef<float>(shape, false, input_values));
    MakeTestInput<float>(builder, "input2", TestInputDef<float>(shape, false, input_values));
    const auto input0 = AddQDQNodePair<uint8_t>(builder, "qdq0", "input0", 1.0f, 0);
    const auto input1 = AddQDQNodePair<uint8_t>(builder, "qdq1", "input1", 1.0f, 0);
    const auto input2 = AddQDQNodePair<uint8_t>(builder, "qdq2", "input2", 1.0f, 0);
    builder.AddNode("Add0", "Add", {input0, input1}, {"add0_out"}, kOnnxDomain);
    const auto add0 = AddQDQNodePair<uint8_t>(builder, "add_qdq", "add0_out", 1.0f, 0);
    builder.AddNode("Add1", "Add", {add0, input2}, {"add1_out"}, kOnnxDomain);
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "add1_out", 1.0f, 0);
  });

  constexpr size_t tensor_count = 6;
  const size_t nbytes = tensor_count * sizeof(float);
  std::array<void*, 4> buffers{};
  auto free_bufs = gsl::finally([&]() {
    for (void* buffer : buffers) {
      env_allocator->Free(env_allocator, buffer);
    }
  });
  try {
    for (void*& buffer : buffers) {
      buffer = env_allocator->Alloc(env_allocator, nbytes);
      ASSERT_NE(buffer, nullptr);
    }
  } catch (const Ort::Exception& e) {
    if (IsRpcMemUnavailable(e)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }
    throw;
  }
  for (size_t i = 0; i < 3; ++i) {
    memcpy(buffers[i], input_values.data(), nbytes);
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Value bound_x0 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(buffers[0]),
                                                 tensor_count, shape.data(), shape.size());
  Ort::Value bound_x1 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(buffers[1]),
                                                 tensor_count, shape.data(), shape.size());
  Ort::Value bound_x2 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(buffers[2]),
                                                 tensor_count, shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(buffers[3]),
                                                tensor_count, shape.data(), shape.size());

  Ort::Session session{*ort_env, model->model_data.data(), model->model_data.size(), so};
  Ort::IoBinding binding(session);
  binding.BindInput("input0", bound_x0);
  binding.BindInput("input1", bound_x1);
  binding.BindInput("input2", bound_x2);
  binding.BindOutput("qdq_out_dq_out", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  const std::array<float, 6> expected = {3.0f, 6.0f, 9.0f, 12.0f, 15.0f, 18.0f};
  const auto* actual = reinterpret_cast<const float*>(buffers[3]);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f);
  }

  auto scoped_dump = gsl::finally([&]() {
    if (::testing::Test::HasFailure()) {
      std::lock_guard<std::mutex> g{capture.mutex};
      for (const auto& message : capture.messages) {
        std::cerr << message << "\n";
      }
    }
  });
  EXPECT_GE(capture.CountContaining(kLogSubstrClientBuf), 4u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 0u);
}

// HOST_ACCESSIBLE describes how memory may be accessed; it does not prove that
// the pointer came from QnnHtpShared. A foreign pointer carrying that metadata
// must safely use clientBuf instead of failing HTP allocation lookup.
TEST_F(QnnHTPBackendTests, untracked_host_accessible_memory_falls_back_to_clientbuf) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  const std::array<int64_t, 2> shape = {3, 2};
  std::array<float, 6> input = {1, 2, 3, 4, 5, 6};
  std::array<float, 6> output{};
  const std::array<float, 6> expected = {1, 4, 9, 16, 25, 36};

  // Deliberately attach QnnHtpShared/HOST_ACCESSIBLE metadata to ordinary
  // process memory. The allocation tracker remains the source of truth.
  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Value bound_x = Ort::Value::CreateTensor(
      info_shared, input.data(), input.size(), shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(
      info_shared, output.data(), output.size(), shape.data(), shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  ASSERT_NO_THROW(session.Run(Ort::RunOptions{}, binding));

  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(output[i], expected[i], 0.5f) << " at index " << i;
  }
  EXPECT_GE(capture.CountContaining(kLogSubstrClientBuf), 2u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 0u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrFallbackWarning), 1u);
}

// With shared-memory binding enabled, automatic allocations must retain CPU
// memory across real QNN -> CPU -> QNN boundaries. Explicit shared-I/O binding
// is covered separately by htp_shared_memory_input_uses_memhandle_branch and
// htp_shared_memory_output_uses_memhandle_branch.
TEST_F(QnnHTPBackendTests, htp_shared_memory_partition_automatic_allocations_use_cpu) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();
  options["enable_htp_fp16_precision"] = "1";

  const std::vector<int64_t> shape = {1, 3, 3};
  std::vector<float> input_values = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [shape, input_values](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "X", TestInputDef<float>(shape, false, input_values));
    MakeTestInput<float>(builder, "scale", TestInputDef<float>({1}, true, std::vector<float>{2}));
    MakeTestInput<float>(builder, "bias", TestInputDef<float>({1}, true, std::vector<float>{1}));
    builder.AddNode("qnn_mul", "Mul", {"X", "scale"}, {"qnn_intermediate"}, kOnnxDomain);
    builder.AddNode("cpu_trilu", "Trilu", {"qnn_intermediate"}, {"cpu_intermediate"}, kOnnxDomain);
    builder.AddNode("qnn_add", "Add", {"cpu_intermediate", "bias"}, {"Y"}, kOnnxDomain);
    builder.MakeOutput("Y");
  });

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);
  so.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  try {
    session = Ort::Session{*ort_env, model->model_data.data(), model->model_data.size(), so};
    // Ensure this is testing an available shared allocator, not graceful
    // degradation when RPCMEM cannot be loaded. The probe is never bound.
    Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
    Ort::Allocator shared_allocator(session, info_shared);
    auto probe = shared_allocator.GetAllocation(64);
    ASSERT_NE(probe.get(), nullptr);
  } catch (const Ort::Exception& e) {
    if (IsRpcMemUnavailable(e)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }
    throw;
  }

  size_t qnn_node_count = 0;
  size_t cpu_node_count = 0;
  size_t qnn_partition_count = 0;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    const auto ep_name = subgraph.GetEpName();
    if (ep_name == kQnnExecutionProvider) {
      ++qnn_partition_count;
    }
    for (const auto& node : subgraph.GetNodes()) {
      const auto node_name = node.GetName();
      if (node_name == "cpu_trilu") {
        ASSERT_EQ(ep_name, kCpuExecutionProvider);
        ++cpu_node_count;
      } else {
        ASSERT_TRUE(node_name == "qnn_mul" || node_name == "qnn_add") << node_name;
        ASSERT_EQ(ep_name, kQnnExecutionProvider) << node_name;
        ++qnn_node_count;
      }
    }
  }
  ASSERT_EQ(qnn_partition_count, 2u);
  ASSERT_EQ(qnn_node_count, 2u);
  ASSERT_EQ(cpu_node_count, 1u);

  const auto input_names = std::array<const char*, 1>{"X"};
  const auto output_names = std::array<const char*, 1>{"Y"};
  Ort::MemoryInfo cpu_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(
      cpu_info, input_values.data(), input_values.size(), shape.data(), shape.size());
  const std::array<float, 9> expected = {3, 5, 7, 1, 11, 13, 1, 1, 19};
  constexpr size_t kRuns = 3;
  for (size_t run = 0; run < kRuns; ++run) {
    // Do not bind a CPU output: ORT must choose the allocation location itself.
    auto outputs = session.Run(Ort::RunOptions{}, input_names.data(), &input, 1, output_names.data(), 1);
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_TRUE(outputs[0].IsTensor());
    const auto output_info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(output_info.GetShape(), shape);
    ASSERT_EQ(output_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const auto memory_info = outputs[0].GetTensorMemoryInfo();
    EXPECT_EQ(memory_info.GetDeviceType(), OrtMemoryInfoDeviceType_CPU);
    EXPECT_EQ(Ort::GetApi().MemoryInfoGetDeviceMemType(memory_info), OrtDeviceMemoryType_DEFAULT);
    const float* actual = outputs[0].GetTensorData<float>();
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "run " << run << ", element " << i;
    }
  }

  // Each QNN partition binds one input and one output. These checks cover the
  // internal QNN-produced intermediate as well as the automatically allocated Y.
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 4u * kRuns);
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 0u);
  EXPECT_EQ(capture.CountContaining("Registering QNN mem handle"), 0u);
}

// ---------------------------------------------------------------------------
// Explicit shared I/O controls. mul_1 has no Q/DQ nodes, so disabling graph-I/O
// quantization offload does not create a CPU/QNN partition boundary here.
//   htp_shared_memory_cross_partition_inference_correct — functional correctness.
//   htp_shared_memory_cross_partition_zero_copy         — all tensors use MEMHANDLE.
// ---------------------------------------------------------------------------

// Verifies inference correctness with explicit shared I/O.
TEST_F(QnnHTPBackendTests, htp_shared_memory_cross_partition_inference_correct) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();
  options["offload_graph_io_quantization"] = "0";

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator shared_allocator(session, info_shared);

  const std::array<int64_t, 2> shape = {3, 2};
  const std::array<float, 6> x_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::array<float, 6> expected = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
  const size_t nbytes = x_vals.size() * sizeof(float);

  auto x_data = shared_allocator.GetAllocation(nbytes);
  auto y_data = shared_allocator.GetAllocation(nbytes);
  ASSERT_NE(x_data.get(), nullptr);
  memcpy(x_data.get(), x_vals.data(), nbytes);

  Ort::Value bound_x = Ort::Value::CreateTensor(
      info_shared, reinterpret_cast<float*>(x_data.get()), x_vals.size(),
      shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(
      info_shared, reinterpret_cast<float*>(y_data.get()), x_vals.size(),
      shape.data(), shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  const float* y_out = reinterpret_cast<const float*>(y_data.get());
  for (size_t i = 0; i < x_vals.size(); ++i) {
    EXPECT_NEAR(y_out[i], expected[i], 0.5f) << " at index " << i;
  }

  const size_t memhandle_count = capture.CountContaining(kLogSubstrMemHandle);
  const size_t clientbuf_count = capture.CountContaining(kLogSubstrClientBuf);
  EXPECT_GE(memhandle_count, 1u) << "Expected MEMHANDLE for shared-memory I/O tensors.";
  if (clientbuf_count > 0) {
    SUCCEED() << "Cross-partition tensors used clientBuf (" << clientbuf_count
              << "); MEMHANDLE used for " << memhandle_count << " tensors.";
  }
}

TEST_F(QnnHTPBackendTests, htp_shared_memory_cross_partition_zero_copy) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();
  options["offload_graph_io_quantization"] = "0";

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator shared_allocator(session, info_shared);

  const std::array<int64_t, 2> shape = {3, 2};
  const std::array<float, 6> x_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::array<float, 6> expected = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
  const size_t nbytes = x_vals.size() * sizeof(float);

  auto x_data = shared_allocator.GetAllocation(nbytes);
  auto y_data = shared_allocator.GetAllocation(nbytes);
  ASSERT_NE(x_data.get(), nullptr);
  memcpy(x_data.get(), x_vals.data(), nbytes);

  Ort::Value bound_x = Ort::Value::CreateTensor(
      info_shared, reinterpret_cast<float*>(x_data.get()), x_vals.size(),
      shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(
      info_shared, reinterpret_cast<float*>(y_data.get()), x_vals.size(),
      shape.data(), shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  // All I/O tensors must use MEMHANDLE — no QNN-internal copy at all.
  EXPECT_GE(capture.CountContaining(kLogSubstrMemHandle), 2u)
      << "Expected MEMHANDLE for all explicitly shared I/O tensors.";
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u)
      << "No clientBuf/RAW path should be taken for explicitly shared I/O.";

  // Verify numerical correctness.
  constexpr float kTol = 0.5f;
  const float* y_out = reinterpret_cast<const float*>(y_data.get());
  for (size_t i = 0; i < x_vals.size(); ++i) {
    EXPECT_NEAR(y_out[i], expected[i], kTol) << " at index " << i;
  }
}

//
//   htp_shared_memory_multi_io                 — model with 2 inputs and 2 outputs; all bound to
//                                                shared memory. Verifies zero-copy scales past the
//                                                single-I/O case that mul_1 covers.
//   htp_shared_memory_mixed_bindings           — one input from shared memory, one from plain CPU.
//                                                Verifies MEMHANDLE and clientBuf co-exist within
//                                                a single Run and the WARNING fires only for the
//                                                CPU-backed tensor.
//   htp_shared_memory_fallback_warning_once    — the WARNING is one-shot per model/session
//                                                across multiple Runs.
//   htp_shared_memory_concurrent_run           — same session, multiple threads calling Run()
//                                                concurrently with per-thread shared-memory I/O.
//                                                Verifies thread safety of graph_exec_mutex_ and
//                                                the mem-handle manager under contention.
// ---------------------------------------------------------------------------

// Uses alloc_tensor_reuse.onnx (2 float32 inputs [10], 2 float32 outputs [10]).
// Graph: outp0 = -(inp0 + inp1); outp1 = -(inp0 - inp1).
TEST_F(QnnHTPBackendTests, htp_shared_memory_multi_io) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "alloc_tensor_reuse.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator shared_allocator(session, info_shared);

  const std::array<int64_t, 1> shape = {10};
  const std::array<float, 10> inp0_values = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::array<float, 10> inp1_values = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

  auto inp0_data = shared_allocator.GetAllocation(inp0_values.size() * sizeof(float));
  auto inp1_data = shared_allocator.GetAllocation(inp1_values.size() * sizeof(float));
  auto outp0_data = shared_allocator.GetAllocation(inp0_values.size() * sizeof(float));
  auto outp1_data = shared_allocator.GetAllocation(inp0_values.size() * sizeof(float));
  ASSERT_NE(inp0_data.get(), nullptr);
  ASSERT_NE(inp1_data.get(), nullptr);
  ASSERT_NE(outp0_data.get(), nullptr);
  ASSERT_NE(outp1_data.get(), nullptr);
  memcpy(inp0_data.get(), inp0_values.data(), sizeof(float) * inp0_values.size());
  memcpy(inp1_data.get(), inp1_values.data(), sizeof(float) * inp1_values.size());

  Ort::Value bound_inp0 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(inp0_data.get()),
                                                   inp0_values.size(), shape.data(), shape.size());
  Ort::Value bound_inp1 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(inp1_data.get()),
                                                   inp1_values.size(), shape.data(), shape.size());
  Ort::Value bound_outp0 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(outp0_data.get()),
                                                    inp0_values.size(), shape.data(), shape.size());
  Ort::Value bound_outp1 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(outp1_data.get()),
                                                    inp0_values.size(), shape.data(), shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("inp0", bound_inp0);
  binding.BindInput("inp1", bound_inp1);
  binding.BindOutput("outp0", bound_outp0);
  binding.BindOutput("outp1", bound_outp1);
  session.Run(Ort::RunOptions{}, binding);

  // Every bound I/O tensor takes the MEMHANDLE branch; no clientBuf/RAW fallback.
  EXPECT_GE(capture.CountContaining(kLogSubstrMemHandle), 4u)
      << "Expected MEMHANDLE branch for all 4 bound I/O tensors (2 inputs + 2 outputs).";
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u)
      << "clientBuf/RAW branch should not appear for any bound I/O tensor.";

  // Sanity check on numerical correctness — HTP is float16 internally so allow slack.
  constexpr float max_abs_err = 1e-2f;
  const float* outp0_out = reinterpret_cast<const float*>(outp0_data.get());
  const float* outp1_out = reinterpret_cast<const float*>(outp1_data.get());
  for (size_t i = 0; i < inp0_values.size(); ++i) {
    const float expected_outp0 = -(inp0_values[i] + inp1_values[i]);
    const float expected_outp1 = -(inp0_values[i] - inp1_values[i]);
    EXPECT_NEAR(outp0_out[i], expected_outp0, max_abs_err) << " at i=" << i;
    EXPECT_NEAR(outp1_out[i], expected_outp1, max_abs_err) << " at i=" << i;
  }
}

// Mixed I/O bindings: some tensors backed by shared memory, some by plain CPU
// within the same Run. Verifies:
//   (1) MEMHANDLE and clientBuf co-exist in one execution.
//   (2) The zero-copy fallback WARNING fires selectively — only for the tensor
//       that opted in via the session option but is bound to CPU memory.
//
// This test mixes shared inputs with a CPU output to exercise the fallback
// path while preserving MEMHANDLE binding for explicitly shared tensors.
TEST_F(QnnHTPBackendTests, htp_shared_memory_mixed_bindings) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "alloc_tensor_reuse.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::MemoryInfo info_cpu("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  Ort::Allocator shared_allocator(session, info_shared);

  const std::array<int64_t, 1> shape = {10};
  const std::array<float, 10> inp0_values = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::array<float, 10> inp1_values = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::array<float, 10> outp1_values_cpu{};

  auto inp0_data = shared_allocator.GetAllocation(inp0_values.size() * sizeof(float));
  auto inp1_data = shared_allocator.GetAllocation(inp1_values.size() * sizeof(float));
  auto outp0_data = shared_allocator.GetAllocation(inp0_values.size() * sizeof(float));
  ASSERT_NE(inp0_data.get(), nullptr);
  ASSERT_NE(inp1_data.get(), nullptr);
  ASSERT_NE(outp0_data.get(), nullptr);
  memcpy(inp0_data.get(), inp0_values.data(), sizeof(float) * inp0_values.size());
  memcpy(inp1_data.get(), inp1_values.data(), sizeof(float) * inp1_values.size());

  Ort::Value bound_inp0 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(inp0_data.get()),
                                                   inp0_values.size(), shape.data(), shape.size());
  Ort::Value bound_inp1 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(inp1_data.get()),
                                                   inp1_values.size(), shape.data(), shape.size());
  Ort::Value bound_outp0 = Ort::Value::CreateTensor(info_shared, reinterpret_cast<float*>(outp0_data.get()),
                                                    inp0_values.size(), shape.data(), shape.size());
  // outp1 → plain CPU, the one that must fall back to RAW/clientBuf.
  Ort::Value bound_outp1 = Ort::Value::CreateTensor(info_cpu, outp1_values_cpu.data(),
                                                    outp1_values_cpu.size(), shape.data(), shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("inp0", bound_inp0);
  binding.BindInput("inp1", bound_inp1);
  binding.BindOutput("outp0", bound_outp0);
  binding.BindOutput("outp1", bound_outp1);
  session.Run(Ort::RunOptions{}, binding);

  // 3 tensors on shared memory (inp0, inp1, outp0) → MEMHANDLE.
  // 1 tensor on plain CPU (outp1) → clientBuf.
  EXPECT_GE(capture.CountContaining(kLogSubstrMemHandle), 3u)
      << "Expected MEMHANDLE for the 3 tensors bound to shared memory.";
  EXPECT_GE(capture.CountContaining(kLogSubstrClientBuf), 1u)
      << "Expected clientBuf for the 1 tensor (outp1) bound to CPU memory.";
  // The WARNING should fire once for the CPU-backed output.
  EXPECT_GE(capture.CountContaining(kLogSubstrFallbackWarning), 1u)
      << "Expected the zero-copy fallback WARNING for the CPU-backed tensor.";
}

// The fallback WARNING is a one-shot per model/session. Running the same
// session multiple times with CPU-backed bindings must produce exactly one
// WARNING across all Runs — not one per tensor or Run.
//
// CPU inputs and outputs remain in regular CPU memory even when shared memory
// is enabled. Both use clientBuf, with one WARNING regardless of the number of
// tensors or Runs.
TEST_F(QnnHTPBackendTests, htp_shared_memory_fallback_warning_once) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions();

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_cpu("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  const std::array<int64_t, 2> x_shape = {3, 2};
  std::array<float, 6> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::array<float, 6> y_values{};

  Ort::Value bound_x = Ort::Value::CreateTensor(info_cpu, x_values.data(), x_values.size(),
                                                x_shape.data(), x_shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(info_cpu, y_values.data(), y_values.size(),
                                                x_shape.data(), x_shape.size());

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);

  constexpr int kRuns = 4;
  for (int i = 0; i < kRuns; ++i) {
    session.Run(Ort::RunOptions{}, binding);
  }

  // mul_1 has one input (X) and one output (Y). Both stay CPU-backed rather
  // than being automatically allocated in shared memory.
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 0u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 2u * kRuns);
  // The WARNING fires exactly ONCE across all kRuns (not once per tensor or Run).
  // If the one-shot guard is broken it would fire kRuns times.
  const size_t warn_count = capture.CountContaining(kLogSubstrFallbackWarning);
  EXPECT_EQ(warn_count, 1u)
      << "Expected exactly 1 WARNING (for CPU-backed I/O) across " << kRuns
      << " Runs, but got " << warn_count << ". One-shot semantics broken?";
}

// Exercises the mem-handle manager's address-keyed cache and the graph_exec_mutex_
// by running the same session multiple times with DIFFERENT data across multiple
// independent threads. Each thread gets its own I/O buffers and runs kRuns times;
// threads overlap in wall-clock time so their Set-up (GetOrRegister) calls contend
// on mem_handles_mutex_.
//
// Note: The QNN HTP backend serializes graphExecute via graph_exec_mutex_; only
// one thread actually executes at a time. This test verifies correct results and
// no crashes under that contention pattern.
TEST_F(QnnHTPBackendTests, htp_shared_memory_concurrent_run) {
  ProviderOptions options = MakeHtpOptions();

  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);

  Ort::Session session{nullptr};
  if (!TryCreateHtpSession(ORT_MODEL_FOLDER "mul_1.onnx", so, session)) {
    GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
  }

  Ort::MemoryInfo info_shared("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeCPU);
  Ort::Allocator shared_allocator(session, info_shared);

  constexpr int kNumThreads = 4;
  constexpr int kRunsPerThread = 5;
  const std::array<int64_t, 2> x_shape = {3, 2};
  // HTP runs float32 as float16; allow sufficient tolerance.
  constexpr float y_max_abs_err = 0.5f;

  // Pre-allocate all per-thread buffers on the main thread. Ort::Allocator
  // internal bookkeeping isn't required to be reentrant from multiple threads;
  // allocating up front keeps this test focused on Run() concurrency.
  struct ThreadBuf {
    Ort::MemoryAllocation x_data;
    Ort::MemoryAllocation y_data;
    std::array<float, 6> x_values;
    std::array<float, 6> expected_y;
  };
  std::vector<ThreadBuf> thread_bufs;
  thread_bufs.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    const float base = static_cast<float>(t + 1);
    ThreadBuf tb{
        shared_allocator.GetAllocation(6 * sizeof(float)),
        shared_allocator.GetAllocation(6 * sizeof(float)),
        {base, base + 1, base + 2, base + 3, base + 4, base + 5},
        {},
    };
    // mul_1 computes X * W, where W is the initializer {1, 2, 3, 4, 5, 6}.
    for (size_t i = 0; i < 6; ++i) {
      tb.expected_y[i] = tb.x_values[i] * static_cast<float>(i + 1);
    }
    ASSERT_NE(tb.x_data.get(), nullptr);
    ASSERT_NE(tb.y_data.get(), nullptr);
    thread_bufs.push_back(std::move(tb));
  }

  std::vector<std::thread> threads;
  std::atomic<int> run_exceptions{0};
  std::atomic<int> output_mismatches{0};
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      auto& tb = thread_bufs[t];
      try {
        for (int r = 0; r < kRunsPerThread; ++r) {
          memcpy(tb.x_data.get(), tb.x_values.data(), sizeof(float) * tb.x_values.size());
          auto* y_values = reinterpret_cast<float*>(tb.y_data.get());
          for (size_t i = 0; i < tb.expected_y.size(); ++i) {
            y_values[i] = -1.0f;
          }

          Ort::Value bound_x = Ort::Value::CreateTensor(
              info_shared, reinterpret_cast<float*>(tb.x_data.get()),
              tb.x_values.size(), x_shape.data(), x_shape.size());
          Ort::Value bound_y = Ort::Value::CreateTensor(
              info_shared, reinterpret_cast<float*>(tb.y_data.get()),
              tb.x_values.size(), x_shape.data(), x_shape.size());

          Ort::IoBinding binding(session);
          binding.BindInput("X", bound_x);
          binding.BindOutput("Y", bound_y);
          session.Run(Ort::RunOptions{}, binding);

          for (size_t i = 0; i < tb.expected_y.size(); ++i) {
            if (!std::isfinite(y_values[i]) ||
                std::abs(y_values[i] - tb.expected_y[i]) > y_max_abs_err) {
              output_mismatches.fetch_add(1);
              break;
            }
          }
        }
      } catch (const std::exception&) {
        run_exceptions.fetch_add(1);
      }
    });
  }

  for (auto& th : threads) {
    th.join();
  }

  EXPECT_EQ(run_exceptions.load(), 0)
      << "Run() threw an exception in one or more threads; "
         "possible crash, deadlock, or assertion failure under concurrent access.";
  EXPECT_EQ(output_mismatches.load(), 0)
      << "One or more concurrent runs returned incorrect output.";
}

// Returns true if QNN EP was created and QNN HTP shared memory allocator is available, false otherwise.
static bool CreateSessionWithQnnEpAndQnnHtpSharedMemoryAllocator(RegisteredEpDeviceUniquePtr& registered_ep_device, const ORTCHAR_T* model_path, Ort::Session& session) {
  ProviderOptions options = MakeHtpOptions();
  Ort::SessionOptions session_options;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, session_options, options);
  return TryCreateHtpSession(model_path, session_options, session);
}

TEST_F(QnnHTPBackendTests, get_allocator_qnn_htp_shared) {
  RegisteredEpDeviceUniquePtr registered_ep_device;
  {
    Ort::Session session{nullptr};

    const ORTCHAR_T* ort_model_path = ORT_MODEL_FOLDER "capi_symbolic_dims.onnx";
    if (!CreateSessionWithQnnEpAndQnnHtpSharedMemoryAllocator(registered_ep_device, ort_model_path, session)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }

    Ort::MemoryInfo info_qnn_htp_shared("QnnHtpShared", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeCPU);
    Ort::Allocator qnn_htp_shared_allocator(session, info_qnn_htp_shared);

    auto allocator_info = qnn_htp_shared_allocator.GetInfo();
    // The EP names its shared memory info per ORT runtime ("QnnShared" or "QnnHtpShared"), so compare
    // against the memory info it advertises rather than the one used to request the allocator.
    const OrtMemoryInfo* ep_shared_info =
        Ort::GetApi().EpDevice_MemoryInfo(registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
    ASSERT_NE(ep_shared_info, nullptr);
    ASSERT_EQ(allocator_info, Ort::ConstMemoryInfo{ep_shared_info});

    void* p = qnn_htp_shared_allocator.Alloc(1024);
    ASSERT_NE(p, nullptr);
    qnn_htp_shared_allocator.Free(p);

    auto mem_allocation = qnn_htp_shared_allocator.GetAllocation(1024);
    ASSERT_NE(mem_allocation.get(), nullptr);
    ASSERT_EQ(mem_allocation.size(), size_t{1024});
  }
}

TEST_F(QnnHTPBackendTests, io_binding_qnn_htp_shared) {
  RegisteredEpDeviceUniquePtr registered_ep_device;
  {
    Ort::Session session{nullptr};
    const ORTCHAR_T* ort_model_path = ORT_MODEL_FOLDER "mul_1.onnx";
    if (!CreateSessionWithQnnEpAndQnnHtpSharedMemoryAllocator(registered_ep_device, ort_model_path, session)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }

    Ort::MemoryInfo info_qnn_htp_shared("QnnHtpShared", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeCPU);

    Ort::Allocator qnn_htp_shared_allocator(session, info_qnn_htp_shared);
    auto allocator_info = qnn_htp_shared_allocator.GetInfo();
    // The EP names its shared memory info per ORT runtime ("QnnShared" or "QnnHtpShared"), so compare
    // against the memory info it advertises rather than the one used to request the allocator.
    const OrtMemoryInfo* ep_shared_info =
        Ort::GetApi().EpDevice_MemoryInfo(registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
    ASSERT_NE(ep_shared_info, nullptr);
    ASSERT_EQ(Ort::ConstMemoryInfo{ep_shared_info}, allocator_info);

    const std::array<int64_t, 2> x_shape = {3, 2};
    std::array<float, 3 * 2> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    auto input_data = qnn_htp_shared_allocator.GetAllocation(x_values.size() * sizeof(float));
    ASSERT_NE(input_data.get(), nullptr);
    memcpy(input_data.get(), x_values.data(), sizeof(float) * x_values.size());

    // Create an OrtValue tensor backed by data on QNN HTP shared memory
    Ort::Value bound_x = Ort::Value::CreateTensor(info_qnn_htp_shared, reinterpret_cast<float*>(input_data.get()), x_values.size(),
                                                  x_shape.data(), x_shape.size());

    // Setup expected output (y) from model. Note that QNN EP runs float32 operators as float16,
    // so the output will not be exactly equal.
    const std::array<int64_t, 2> expected_y_shape = {3, 2};
    const std::array<float, 3 * 2> expected_y = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
    constexpr float y_max_abs_err = 1e-5f;
    auto output_data = qnn_htp_shared_allocator.GetAllocation(expected_y.size() * sizeof(float));
    ASSERT_NE(output_data.get(), nullptr);

    // Create an OrtValue tensor backed by data on QNN HTP shared memory
    Ort::Value bound_y = Ort::Value::CreateTensor(info_qnn_htp_shared, reinterpret_cast<float*>(output_data.get()),
                                                  expected_y.size(), expected_y_shape.data(), expected_y_shape.size());

    Ort::IoBinding binding(session);
    binding.BindInput("X", bound_x);
    binding.BindOutput("Y", bound_y);

    session.Run(Ort::RunOptions(), binding);

    // Check the values against the bound raw memory
    {
      gsl::span y{reinterpret_cast<const float*>(output_data.get()), expected_y.size()};
      EXPECT_THAT(expected_y, ::testing::Pointwise(::testing::FloatNear(y_max_abs_err), y));
    }

    // Now compare values via GetOutputValues
    {
      std::vector<Ort::Value> output_values = binding.GetOutputValues();
      ASSERT_EQ(output_values.size(), 1U);
      const Ort::Value& Y_value = output_values[0];
      ASSERT_TRUE(Y_value.IsTensor());
      Ort::TensorTypeAndShapeInfo type_info = Y_value.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, type_info.GetElementType());
      auto count = type_info.GetElementCount();
      ASSERT_EQ(expected_y.size(), count);

      gsl::span y{Y_value.GetTensorData<float>(), count};
      EXPECT_THAT(expected_y, ::testing::Pointwise(::testing::FloatNear(y_max_abs_err), y));
    }

    {
      std::vector<std::string> output_names = binding.GetOutputNames();
      ASSERT_EQ(1U, output_names.size());
      ASSERT_EQ(output_names[0].compare("Y"), 0);
    }

    // Now replace binding of Y with an on device binding instead of pre-allocated memory.
    // This is when we can not allocate an OrtValue due to unknown dimensions
    {
      binding.BindOutput("Y", info_qnn_htp_shared);
      session.Run(Ort::RunOptions(), binding);
    }

    // Check the output value allocated based on the device binding.
    {
      std::vector<Ort::Value> output_values = binding.GetOutputValues();
      ASSERT_EQ(output_values.size(), 1U);
      const Ort::Value& Y_value = output_values[0];
      ASSERT_TRUE(Y_value.IsTensor());
      Ort::TensorTypeAndShapeInfo type_info = Y_value.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, type_info.GetElementType());
      auto count = type_info.GetElementCount();
      ASSERT_EQ(expected_y.size(), count);

      gsl::span y{Y_value.GetTensorData<float>(), count};
      EXPECT_THAT(expected_y, ::testing::Pointwise(::testing::FloatNear(y_max_abs_err), y));
    }

    // Clean up
    binding.ClearBoundInputs();
    binding.ClearBoundOutputs();
  }
}

TEST_F(QnnHTPBackendTests, io_binding_qnn_htp_shared_offset) {
  RegisteredEpDeviceUniquePtr registered_ep_device;
  {
    Ort::Session session{nullptr};
    const ORTCHAR_T* ort_model_path = ORT_MODEL_FOLDER "mul_1.onnx";
    if (!CreateSessionWithQnnEpAndQnnHtpSharedMemoryAllocator(registered_ep_device, ort_model_path, session)) {
      GTEST_SKIP() << "HTP shared memory allocator is unavailable.";
    }

    Ort::MemoryInfo info_qnn_htp_shared("QnnHtpShared", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeCPU);

    Ort::Allocator qnn_htp_shared_allocator(session, info_qnn_htp_shared);
    auto allocator_info = qnn_htp_shared_allocator.GetInfo();
    // The EP names its shared memory info per ORT runtime ("QnnShared" or "QnnHtpShared"), so compare
    // against the memory info it advertises rather than the one used to request the allocator.
    const OrtMemoryInfo* ep_shared_info =
        Ort::GetApi().EpDevice_MemoryInfo(registered_ep_device.get(), OrtDeviceMemoryType_HOST_ACCESSIBLE);
    ASSERT_NE(ep_shared_info, nullptr);
    ASSERT_EQ(Ort::ConstMemoryInfo{ep_shared_info}, allocator_info);

    const std::array<int64_t, 2> x_shape = {3, 2};
    std::array<float, 3 * 2> x_values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

    const size_t x_allocation_offset_bytes = 4 * sizeof(float);
    const size_t x_allocation_size_bytes = x_allocation_offset_bytes + x_values.size() * sizeof(float);

    auto input_data_base = qnn_htp_shared_allocator.GetAllocation(x_allocation_size_bytes);
    ASSERT_NE(input_data_base.get(), nullptr);

    auto input_data = reinterpret_cast<float*>(static_cast<uint8_t*>(input_data_base.get()) + x_allocation_offset_bytes);
    memcpy(input_data, x_values.data(), sizeof(float) * x_values.size());

    // Create an OrtValue tensor backed by data on QNN HTP shared memory
    Ort::Value bound_x = Ort::Value::CreateTensor(info_qnn_htp_shared, input_data, x_values.size(),
                                                  x_shape.data(), x_shape.size());

    // Setup expected output (y) from model. Note that QNN EP runs float32 operators as float16,
    // so the output will not be exactly equal.
    const std::array<int64_t, 2> expected_y_shape = {3, 2};
    const std::array<float, 3 * 2> expected_y = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
    constexpr float y_max_abs_err = 1e-5f;

    const size_t y_allocation_offset_bytes = 4 * sizeof(float);
    const size_t y_allocation_size_bytes = y_allocation_offset_bytes + expected_y.size() * sizeof(float);

    auto output_data_base = qnn_htp_shared_allocator.GetAllocation(y_allocation_size_bytes);
    ASSERT_NE(output_data_base.get(), nullptr);

    auto output_data = reinterpret_cast<float*>(static_cast<uint8_t*>(output_data_base.get()) + y_allocation_offset_bytes);

    // Create an OrtValue tensor backed by data on QNN HTP shared memory
    Ort::Value bound_y = Ort::Value::CreateTensor(info_qnn_htp_shared, output_data,
                                                  expected_y.size(), expected_y_shape.data(), expected_y_shape.size());

    Ort::IoBinding binding(session);
    binding.BindInput("X", bound_x);
    binding.BindOutput("Y", bound_y);

    session.Run(Ort::RunOptions(), binding);

    // Check the values against the bound raw memory
    {
      gsl::span y{output_data, expected_y.size()};
      EXPECT_THAT(expected_y, ::testing::Pointwise(::testing::FloatNear(y_max_abs_err), y));
    }

    // Now compare values via GetOutputValues
    {
      std::vector<Ort::Value> output_values = binding.GetOutputValues();
      ASSERT_EQ(output_values.size(), 1U);
      const Ort::Value& Y_value = output_values[0];
      ASSERT_TRUE(Y_value.IsTensor());
      Ort::TensorTypeAndShapeInfo type_info = Y_value.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, type_info.GetElementType());
      auto count = type_info.GetElementCount();
      ASSERT_EQ(expected_y.size(), count);

      gsl::span y{Y_value.GetTensorData<float>(), count};
      EXPECT_THAT(expected_y, ::testing::Pointwise(::testing::FloatNear(y_max_abs_err), y));
    }

    {
      std::vector<std::string> output_names = binding.GetOutputNames();
      ASSERT_EQ(1U, output_names.size());
      ASSERT_EQ(output_names[0].compare("Y"), 0);
    }

    // Now replace binding of Y with an on device binding instead of pre-allocated memory.
    // This is when we can not allocate an OrtValue due to unknown dimensions
    {
      binding.BindOutput("Y", info_qnn_htp_shared);
      session.Run(Ort::RunOptions(), binding);
    }

    // Check the output value allocated based on the device binding.
    {
      std::vector<Ort::Value> output_values = binding.GetOutputValues();
      ASSERT_EQ(output_values.size(), 1U);
      const Ort::Value& Y_value = output_values[0];
      ASSERT_TRUE(Y_value.IsTensor());
      Ort::TensorTypeAndShapeInfo type_info = Y_value.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, type_info.GetElementType());
      auto count = type_info.GetElementCount();
      ASSERT_EQ(expected_y.size(), count);

      gsl::span y{Y_value.GetTensorData<float>(), count};
      EXPECT_THAT(expected_y, ::testing::Pointwise(::testing::FloatNear(y_max_abs_err), y));
    }

    // Clean up
    binding.ClearBoundInputs();
    binding.ClearBoundOutputs();
  }
}

#if defined(_WIN32)
// ---------------------------------------------------------------------------
// App-owned host allocations imported with ORT_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION.
// The buffer is registered with FastRPC once at import time and its QNN mem handle is retained across runs.
// ---------------------------------------------------------------------------
namespace {

constexpr size_t kImportAlignment = 4096;
constexpr std::string_view kLogSubstrImportedRegistration = "imported host memory";

struct AlignedFree {
  void operator()(void* p) const { _aligned_free(p); }
};

// Owns an importer plus page-aligned buffers imported through it.
class HostImport {
 public:
  explicit HostImport(const OrtEpDevice* ep_device) {
    Ort::ThrowOnError(Ort::GetInteropApi().CreateExternalResourceImporterForDevice(ep_device, &importer_));
  }
  ~HostImport() {
    ReleaseHandles();
    Ort::GetInteropApi().ReleaseExternalResourceImporter(importer_);
  }

  bool CanImport() const {
    bool supported = false;
    Ort::ThrowOnError(Ort::GetInteropApi().CanImportMemory(
        importer_, ORT_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION, &supported));
    return supported;
  }

  // Imports a new page-aligned buffer of kImportAlignment bytes. Returns its index, or -1 on import failure.
  int ImportBuffer() {
    imports_.reserve(imports_.size() + 1);  // so publishing the record below cannot throw

    ImportedBuffer entry;
    entry.buffer.reset(_aligned_malloc(kImportAlignment, kImportAlignment));
    if (entry.buffer == nullptr) {
      last_error_ = "_aligned_malloc failed";
      return -1;
    }
    memset(entry.buffer.get(), 0, kImportAlignment);

    OrtExternalMemoryDescriptor desc{};
    desc.version = ORT_API_VERSION;
    desc.handle_type = ORT_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION;
    desc.native_handle = entry.buffer.get();
    desc.size_bytes = kImportAlignment;
    // From here `entry` owns the handle, so any failure releases it before freeing the buffer.
    if (OrtStatus* status = Ort::GetInteropApi().ImportMemory(importer_, &desc, &entry.handle); status != nullptr) {
      last_error_ = Ort::GetApi().GetErrorMessage(status);
      Ort::GetApi().ReleaseStatus(status);
      return -1;
    }
    imports_.push_back(std::move(entry));  // capacity reserved above
    return static_cast<int>(imports_.size() - 1);
  }

  // Creates a tensor of any type and shape over imported buffer `index`, `offset` bytes in. Several tensors may share
  // one buffer.
  Ort::Value CreateTensor(int index, ONNXTensorElementDataType type, const std::vector<int64_t>& shape,
                          size_t offset = 0) {
    OrtExternalTensorDescriptor tensor_desc{};
    tensor_desc.version = ORT_API_VERSION;
    tensor_desc.element_type = type;
    tensor_desc.shape = shape.data();
    tensor_desc.rank = shape.size();
    tensor_desc.offset_bytes = offset;
    OrtValue* raw_value = nullptr;
    Ort::ThrowOnError(Ort::GetInteropApi().CreateTensorFromMemory(importer_, imports_.at(index).handle, &tensor_desc,
                                                                  &raw_value));
    return Ort::Value{raw_value};
  }

  std::byte* Data(int index) { return static_cast<std::byte*>(imports_.at(index).buffer.get()); }

  // Imports a new page-aligned buffer and returns a float tensor over it, `tensor_offset` bytes into the buffer.
  // Returns nullptr on import failure.
  float* ImportFloatTensor(const std::array<int64_t, 2>& shape, Ort::Value& value, size_t tensor_offset = 0) {
    const size_t count = static_cast<size_t>(shape[0] * shape[1]);
    EXPECT_LE(tensor_offset + count * sizeof(float), kImportAlignment);
    const int index = ImportBuffer();
    if (index < 0) {
      return nullptr;
    }
    value = CreateTensor(index, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {shape[0], shape[1]}, tensor_offset);
    return reinterpret_cast<float*>(Data(index) + tensor_offset);
  }

  // Releases each import handle (deregisters QNN mem handles, then FastRPC), then frees its buffer.
  void ReleaseHandles() { imports_.clear(); }

  const std::string& LastError() const { return last_error_; }

 private:
  // One import: releases the handle before freeing the buffer it maps.
  struct ImportedBuffer {
    ImportedBuffer() = default;
    ImportedBuffer(ImportedBuffer&& other) noexcept
        : buffer{std::move(other.buffer)}, handle{std::exchange(other.handle, nullptr)} {}
    ImportedBuffer& operator=(ImportedBuffer&&) = delete;
    ImportedBuffer(const ImportedBuffer&) = delete;
    ImportedBuffer& operator=(const ImportedBuffer&) = delete;
    ~ImportedBuffer() {
      if (handle != nullptr) {
        Ort::GetInteropApi().ReleaseExternalMemoryHandle(handle);
      }
      // `buffer` is freed after this body runs.
    }

    std::unique_ptr<void, AlignedFree> buffer;
    OrtExternalMemoryHandle* handle = nullptr;
  };

  OrtExternalResourceImporter* importer_ = nullptr;
  std::vector<ImportedBuffer> imports_;
  std::string last_error_;
};

// One QNN context executes each imported buffer's mem handle, registered for one tensor's shape and data type, with
// tensors of other shapes, data types and smaller sizes, as graph inputs and outputs. The model has four independent
// Add(x, x) branches; buffers are moved between its ports from run to run.
TEST_F(QnnHTPBackendTests, host_allocation_import_registration_reused_across_shapes_and_types) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  constexpr auto kFloat = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  constexpr auto kInt32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  struct Port {
    std::string input;
    std::string output;
    ONNXTensorElementDataType type;
    std::vector<int64_t> shape;
  };
  // 24-, 24-, 24- and 8-byte ports.
  const std::vector<Port> ports = {
      {"X", "Y", kFloat, {3, 2}}, {"XR", "YR", kFloat, {6}}, {"XI", "YI", kInt32, {6}}, {"XS", "YS", kFloat, {2}}};

  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [&ports, kFloat](ModelTestBuilder& builder) {
    for (const auto& port : ports) {
      if (port.type == kFloat) {
        builder.MakeInput<float>(port.input, port.shape, std::vector<float>(SizeOfShape(port.shape)));
        builder.MakeOutput<float>(port.output, port.shape);
      } else {
        builder.MakeInput<int32_t>(port.input, port.shape, std::vector<int32_t>(SizeOfShape(port.shape)));
        builder.MakeOutput<int32_t>(port.output, port.shape);
      }
      builder.AddNode("add_" + port.input, "Add", {port.input, port.input}, {port.output}, kOnnxDomain);
    }
  });

  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);
  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);
  ASSERT_NE(registered_ep_device, nullptr);
  HostImport import{registered_ep_device.get()};
  ASSERT_TRUE(import.CanImport());
  Ort::Session session{*ort_env, model->model_data.data(), model->model_data.size(), so};

  // Input buffers P..U and output buffers OY..OYS; each is registered by the first port it is bound to.
  enum Buffer { P,
                Q,
                R,
                S,
                T,
                U,
                OY,
                OYR,
                OYI,
                OYS,
                kNumBuffers };
  std::vector<int> buffers;
  for (int b = 0; b < kNumBuffers; ++b) {
    buffers.push_back(import.ImportBuffer());
    ASSERT_GE(buffers.back(), 0) << import.LastError();
  }

  struct Run {
    const char* label;
    std::array<Buffer, 4> inputs;   // buffers for X, XR, XI, XS
    std::array<Buffer, 4> outputs;  // buffers for Y, YR, YI, YS
  };
  const std::array<Buffer, 4> default_outputs = {OY, OYR, OYI, OYS};
  const std::vector<Run> runs = {
      {"baseline: first registrations", {P, Q, R, S}, default_outputs},
      {"inputs: reshape, retype, reshape + retype", {Q, R, P, T}, default_outputs},
      {"inputs: reshape + retype, reshape, retype", {R, P, Q, S}, default_outputs},
      {"input: smaller tensor than the registration", {Q, R, U, P}, default_outputs},
      {"outputs: reshape, retype, reshape + retype", {P, Q, R, S}, {OYR, OYI, OY, OYS}},
      {"output: smaller tensor than the registration", {P, R, U, S}, {OY, OYR, OYI, Q}},
  };

  for (size_t r = 0; r < runs.size(); ++r) {
    SCOPED_TRACE(runs[r].label);
    Ort::IoBinding binding(session);
    std::vector<Ort::Value> values;
    std::vector<std::vector<double>> expected(ports.size());
    for (size_t p = 0; p < ports.size(); ++p) {
      const Port& port = ports[p];
      const size_t count = SizeOfShape(port.shape);
      std::byte* in = import.Data(buffers[runs[r].inputs[p]]);
      std::byte* out = import.Data(buffers[runs[r].outputs[p]]);
      for (size_t i = 0; i < count; ++i) {
        const int v = static_cast<int>(10 * r + i + 1);  // new values every run catch a stale binding
        expected[p].push_back(2.0 * v);
        if (port.type == kFloat) {
          reinterpret_cast<float*>(in)[i] = static_cast<float>(v);
          reinterpret_cast<float*>(out)[i] = -777.0f;
        } else {
          reinterpret_cast<int32_t*>(in)[i] = v;
          reinterpret_cast<int32_t*>(out)[i] = -777;
        }
      }
      values.push_back(import.CreateTensor(buffers[runs[r].inputs[p]], port.type, port.shape));
      binding.BindInput(port.input.c_str(), values.back());
      values.push_back(import.CreateTensor(buffers[runs[r].outputs[p]], port.type, port.shape));
      binding.BindOutput(port.output.c_str(), values.back());
    }

    ASSERT_NO_THROW(session.Run(Ort::RunOptions{}, binding));
    for (size_t p = 0; p < ports.size(); ++p) {
      const std::byte* out = import.Data(buffers[runs[r].outputs[p]]);
      for (size_t i = 0; i < expected[p].size(); ++i) {
        const double got = ports[p].type == kFloat ? reinterpret_cast<const float*>(out)[i]
                                                   : reinterpret_cast<const int32_t*>(out)[i];
        EXPECT_NEAR(got, expected[p][i], 0.5) << ports[p].output << " index " << i;
      }
    }
    binding.ClearBoundInputs();
    binding.ClearBoundOutputs();
  }

  // Every port of every run was bound by mem handle; nothing fell back to clientBuf.
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 8 * runs.size());
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrFallbackWarning), 0u);
  // One registration per buffer (10); reuse never re-registers. (Registration logs go to the backend manager's
  // logger, which may not be the session logger, so this is an upper bound.)
  EXPECT_LE(capture.CountContaining(kLogSubstrImportedRegistration), static_cast<size_t>(kNumBuffers));
}

// mul_1.onnx computes Y = X * W, where W is the initializer {1, 2, 3, 4, 5, 6}.
float Mul1Weight(int i) { return static_cast<float>(i + 1); }

struct ImportedHostMemoryRunOptions {
  bool enable_shared_memory_allocator = false;
  bool release_handles_before_session = true;
  int num_runs = 2;
  size_t tensor_offset = 0;      // byte offset of each tensor inside its imported buffer
  int num_sessions = 1;          // sessions sharing the same imported buffers (one QNN context each)
  bool from_ep_context = false;  // load the sessions from an EPContext model compiled with the same options

  // Chainable setters (designated initializers need C++20; the test target builds as C++17).
  ImportedHostMemoryRunOptions& SharedMemoryAllocator(bool v) {
    enable_shared_memory_allocator = v;
    return *this;
  }
  ImportedHostMemoryRunOptions& ReleaseHandlesBeforeSession(bool v) {
    release_handles_before_session = v;
    return *this;
  }
  ImportedHostMemoryRunOptions& NumRuns(int v) {
    num_runs = v;
    return *this;
  }
  ImportedHostMemoryRunOptions& TensorOffset(size_t v) {
    tensor_offset = v;
    return *this;
  }
  ImportedHostMemoryRunOptions& NumSessions(int v) {
    num_sessions = v;
    return *this;
  }
  ImportedHostMemoryRunOptions& FromEpContext(bool v) {
    from_ep_context = v;
    return *this;
  }
};

// Compiles mul_1.onnx into an EPContext model at `ctx_path` with `options`; with `embed_mode` false the QNN context
// binary is written next to it. Uses its own EP registration, released before returning.
void CompileMul1EpContextModel(const ProviderOptions& options, const std::filesystem::path& ctx_path,
                               bool embed_mode = true) {
  std::filesystem::remove(ctx_path);
  Ort::SessionOptions gen_so;
  gen_so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
  gen_so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.string().c_str());
  gen_so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, embed_mode ? "1" : "0");
  RegisteredEpDeviceUniquePtr gen_ep_device;
  RegisterQnnHtpSharedMemoryEp(gen_ep_device, gen_so, options);
  {
    Ort::Session gen_session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", gen_so};
  }
  ASSERT_TRUE(std::filesystem::exists(ctx_path));
}

// Runs mul_1 `num_runs` times per session on imported host buffers and checks results and zero-copy binding. X
// changes on every run so a stale binding would be caught.
void RunMulWithImportedHostMemory(const ImportedHostMemoryRunOptions& opts) {
  const int num_runs = opts.num_runs;
  ProviderOptions options = MakeHtpOptions(opts.enable_shared_memory_allocator);

  // An EPContext binary is prepared with graph I/O as RAW unless the shared-memory option is on; it is executed as
  // MEMHANDLE either way.
  const std::filesystem::path ctx_path =
      opts.enable_shared_memory_allocator ? "./testdata/host_import_mul_1_shared_ctx.onnx"
                                          : "./testdata/host_import_mul_1_ctx.onnx";
  if (opts.from_ep_context) {
    CompileMul1EpContextModel(options, ctx_path);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
  auto remove_ctx = gsl::finally([&]() {
    if (opts.from_ep_context) {
      std::filesystem::remove(ctx_path);
    }
  });

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);
  ASSERT_NE(registered_ep_device, nullptr);

  auto import = std::make_unique<HostImport>(registered_ep_device.get());
  // The QNN HTP device always reports HOST_ALLOCATION import, so a failed import is a real failure, not a skip.
  ASSERT_TRUE(import->CanImport());

  const std::array<int64_t, 2> shape = {3, 2};
  Ort::Value bound_x{nullptr};
  Ort::Value bound_y{nullptr};
  float* x = import->ImportFloatTensor(shape, bound_x, opts.tensor_offset);
  ASSERT_NE(x, nullptr) << import->LastError();
  float* y = import->ImportFloatTensor(shape, bound_y, opts.tensor_offset);
  ASSERT_NE(y, nullptr) << import->LastError();

  std::vector<std::unique_ptr<Ort::Session>> sessions;
  std::vector<Ort::IoBinding> bindings;
  for (int s = 0; s < opts.num_sessions; ++s) {
    sessions.push_back(opts.from_ep_context
                           ? std::make_unique<Ort::Session>(*ort_env, ctx_path.c_str(), so)
                           : std::make_unique<Ort::Session>(*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", so));
    bindings.emplace_back(*sessions.back());
    bindings.back().BindInput("X", bound_x);
    bindings.back().BindOutput("Y", bound_y);
  }

  for (int run = 0; run < num_runs; ++run) {
    for (int s = 0; s < opts.num_sessions; ++s) {
      for (int i = 0; i < 6; ++i) {
        x[i] = static_cast<float>(i + 1 + run + s);
      }
      sessions[s]->Run(Ort::RunOptions{}, bindings[s]);
      for (int i = 0; i < 6; ++i) {
        const float expected = x[i] * Mul1Weight(i);
        EXPECT_NEAR(y[i], expected, 0.5f) << " session " << s << " run " << run << " index " << i;
      }
    }
  }

  auto scoped_dump = gsl::finally([&]() {
    if (::testing::Test::HasFailure()) {
      std::lock_guard<std::mutex> g{capture.mutex};
      for (const auto& m : capture.messages) {
        if (m.find("Qnn_Tensor_t") != std::string::npos || m.find("mem handle") != std::string::npos) {
          std::cerr << "  " << m << "\n";
        }
      }
    }
  });

  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), static_cast<size_t>(2 * num_runs * opts.num_sessions));
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrFallbackWarning), 0u);
  // At most one QNN registration per imported tensor; later runs reuse it. (Registration logs go to the backend
  // manager's logger, which may not be the session logger, so this only guards against re-registration.
  // Exactly-once registration is covered by QnnUnit_HostAllocationImportBackendTest.)
  EXPECT_LE(capture.CountContaining(kLogSubstrImportedRegistration), static_cast<size_t>(2 * opts.num_sessions));

  for (auto& binding : bindings) {
    binding.ClearBoundInputs();
    binding.ClearBoundOutputs();
  }
  bindings.clear();
  bound_x = Ort::Value{nullptr};
  bound_y = Ort::Value{nullptr};
  if (opts.release_handles_before_session) {
    import->ReleaseHandles();
    sessions.clear();
  } else {
    sessions.clear();
    import->ReleaseHandles();
  }
  import.reset();
}

// Registers QNN EP on its NPU device with `options`. RegisterQnnEpLibrary infers the device from backend_path, so a
// QnnHtp.dll wrapper such as QnnMockSSR.dll would select the CPU device, whose importer does not accept host
// allocations.
void RegisterQnnNpuEp(RegisteredEpDeviceUniquePtr& registered_ep_device,
                      Ort::SessionOptions& session_options,
                      const ProviderOptions& options) {
  ProviderOptions npu_selection = options;
  npu_selection["backend_path"] = "QnnHtp.dll";
  Ort::SessionOptions selection_only;  // receives the EP appended with `npu_selection`; not used for a session
  RegisterQnnEpLibrary(registered_ep_device, selection_only, kQnnExecutionProvider, npu_selection);
  if (registered_ep_device == nullptr) {
    return;
  }
  session_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(registered_ep_device.get())}, options);
}

// SSR recovery with imported host memory, simulated by QnnMockSSR.dll: it forwards to QnnHtp.dll but fails the first
// graphExecute with QNN_COMMON_ERROR_SYSTEM_COMMUNICATION. QNN EP then frees the QNN context (deregistering the
// imports' QNN mem handles first), reloads it from the context binary on disk and binds again, which registers the
// imports in the new context from the FastRPC mapping made at import time. The mock does not restart the DSP, so this
// covers QNN EP's handling, not whether a FastRPC mapping survives a real SSR.
void RunMulWithImportedHostMemoryThroughMockSsr(bool release_handles_before_session) {
  const std::filesystem::path ctx_dir = "./testdata/host_import_mock_ssr";
  std::filesystem::remove_all(ctx_dir);
  std::filesystem::create_directories(ctx_dir);
  auto remove_ctx = gsl::finally([&]() { std::filesystem::remove_all(ctx_dir); });
  const std::filesystem::path ctx_path = ctx_dir / "mul_1_ctx.onnx";

  // Recovery reloads from a context binary on disk, so compile with embed_mode=0, using the real HTP backend.
  CompileMul1EpContextModel(MakeHtpOptions(/*enable_shared_memory*/ false), ctx_path, /*embed_mode*/ false);
  if (::testing::Test::HasFatalFailure()) {
    return;
  }

  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);
  options["backend_path"] = "QnnMockSSR.dll";
  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnNpuEp(registered_ep_device, so, options);
  ASSERT_NE(registered_ep_device, nullptr);

  auto import = std::make_unique<HostImport>(registered_ep_device.get());
  ASSERT_TRUE(import->CanImport());
  const std::array<int64_t, 2> shape = {3, 2};
  Ort::Value bound_x{nullptr};
  Ort::Value bound_y{nullptr};
  float* x = import->ImportFloatTensor(shape, bound_x);
  ASSERT_NE(x, nullptr) << import->LastError();
  float* y = import->ImportFloatTensor(shape, bound_y);
  ASSERT_NE(y, nullptr) << import->LastError();

  auto session = std::make_unique<Ort::Session>(*ort_env, ctx_path.c_str(), so);

  // Arm the mock in its default mode: one recoverable SSR on the next graphExecute, then forward to HTP. Its other
  // modes are process-wide, so reset them in case an earlier test left one set.
  const HMODULE mock = GetModuleHandleW(L"QnnMockSSR.dll");
  ASSERT_NE(mock, nullptr) << "QnnMockSSR.dll is not loaded in this process.";
  const auto set_always_crash = reinterpret_cast<void (*)(bool)>(GetProcAddress(mock, "SetMockSSRAlwaysCrash"));
  const auto set_fatal_error = reinterpret_cast<void (*)(bool)>(GetProcAddress(mock, "SetMockSSRFatalError"));
  const auto set_retry_error = reinterpret_cast<void (*)(uint32_t)>(GetProcAddress(mock, "SetMockSSRRetryError"));
  const auto set_injection_point =
      reinterpret_cast<void (*)(uint32_t)>(GetProcAddress(mock, "SetMockSSRInjectionPoint"));
  ASSERT_TRUE(set_always_crash != nullptr && set_fatal_error != nullptr && set_retry_error != nullptr &&
              set_injection_point != nullptr)
      << "QnnMockSSR.dll does not export the expected controls; rebuild it from the current source.";
  set_always_crash(false);
  set_fatal_error(false);
  set_retry_error(/*forward to HTP*/ 0);
  set_injection_point(/*kGraphExecute*/ 0);  // also re-arms the one-shot SSR

  Ort::IoBinding binding{*session};
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);

  // Run 0 hits SSR and is retried in the recovered context; runs 1 and 2 reuse that context's registrations.
  constexpr int kNumRuns = 3;
  for (int run = 0; run < kNumRuns; ++run) {
    for (int i = 0; i < 6; ++i) {
      x[i] = static_cast<float>(i + 1 + run);
      y[i] = -777.0f;
    }
    ASSERT_NO_THROW(session->Run(Ort::RunOptions{}, binding)) << "run " << run;
    for (int i = 0; i < 6; ++i) {
      EXPECT_NEAR(y[i], x[i] * Mul1Weight(i), 0.5f) << " run " << run << " index " << i;
    }
  }

  auto scoped_dump = gsl::finally([&]() {
    if (::testing::Test::HasFailure()) {
      std::lock_guard<std::mutex> g{capture.mutex};
      for (const auto& m : capture.messages) {
        if (m.find("SSR") != std::string::npos || m.find("mem handle") != std::string::npos ||
            m.find("Qnn_Tensor_t") != std::string::npos) {
          std::cerr << "  " << m << "\n";
        }
      }
    }
  });

  EXPECT_EQ(capture.CountContaining("SSR recovery succeeded"), 1u);
  // X and Y are bound by mem handle on every attempt: twice in run 0 (before and after recovery), once per later run.
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), static_cast<size_t>(2 * (kNumRuns + 1)));
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrFallbackWarning), 0u);
  // At most one registration per import in each of the two contexts. (Registration logs go to the backend manager's
  // logger, which may not be the session logger, so this is an upper bound.)
  EXPECT_LE(capture.CountContaining(kLogSubstrImportedRegistration), 4u);

  // Releasing either first deregisters the recovered context's handles exactly once; the hooks attached for the freed
  // context are already inert.
  binding.ClearBoundInputs();
  binding.ClearBoundOutputs();
  bound_x = Ort::Value{nullptr};
  bound_y = Ort::Value{nullptr};
  if (release_handles_before_session) {
    import->ReleaseHandles();
    session.reset();
  } else {
    session.reset();
    import->ReleaseHandles();
  }
  import.reset();
}

}  // namespace

TEST_F(QnnHTPBackendTests, host_allocation_import_retains_registration_across_runs) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  // The option is off, so graph I/O is built as RAW and bound as MEMHANDLE at execute time.
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.SharedMemoryAllocator(false).NumRuns(3));
}

TEST_F(QnnHTPBackendTests, host_allocation_import_session_destroyed_before_release) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.ReleaseHandlesBeforeSession(false));
}

TEST_F(QnnHTPBackendTests, host_allocation_import_coexists_with_shared_memory_allocator) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.SharedMemoryAllocator(true));
}

// The tensor starts inside the imported buffer, so QNN registers it at a non-zero offset in the FastRPC mapping.
TEST_F(QnnHTPBackendTests, host_allocation_import_tensor_at_offset) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.TensorOffset(256));
}

// Two sessions (two QNN contexts) bind the same imports; each context registers its own mem handles.
TEST_F(QnnHTPBackendTests, host_allocation_import_shared_by_two_sessions) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.NumSessions(2));
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.ReleaseHandlesBeforeSession(false).NumSessions(2));
}

// Sessions loaded from a cached EPContext model, compiled with the shared-memory option off (graph I/O prepared as
// RAW) and on (prepared as MEMHANDLE).
TEST_F(QnnHTPBackendTests, host_allocation_import_from_ep_context) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.SharedMemoryAllocator(false).FromEpContext(true));
  RunMulWithImportedHostMemory(ImportedHostMemoryRunOptions{}.SharedMemoryAllocator(true).FromEpContext(true));
}

TEST_F(QnnHTPBackendTests, host_allocation_import_survives_mock_ssr_release_before_session) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemoryThroughMockSsr(/*release_handles_before_session*/ true);
}

TEST_F(QnnHTPBackendTests, host_allocation_import_survives_mock_ssr_release_after_session) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMulWithImportedHostMemoryThroughMockSsr(/*release_handles_before_session*/ false);
}

// A CPU consumer reads a QNN output written into imported memory directly, and writes its own output into imported
// memory: QNN (Y = X * W) -> CPU EP (Z = Y * W).
void RunQnnThenCpuOnImportedHostMemory(bool enable_shared_memory_allocator) {
  ProviderOptions options = MakeHtpOptions(enable_shared_memory_allocator);
  LogCapture capture;
  Ort::SessionOptions qnn_so;
  AttachQnnTestLogCapture(qnn_so, capture);
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, qnn_so, options);
  ASSERT_NE(registered_ep_device, nullptr);

  HostImport import{registered_ep_device.get()};
  ASSERT_TRUE(import.CanImport());
  const std::array<int64_t, 2> shape = {3, 2};
  Ort::Value bound_x{nullptr};
  Ort::Value bound_y{nullptr};
  Ort::Value bound_z{nullptr};
  float* x = import.ImportFloatTensor(shape, bound_x);
  float* y = import.ImportFloatTensor(shape, bound_y);
  float* z = import.ImportFloatTensor(shape, bound_z);
  ASSERT_TRUE(x != nullptr && y != nullptr && z != nullptr) << import.LastError();

  Ort::Session qnn_session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", qnn_so};
  Ort::SessionOptions cpu_so;  // CPU EP only
  Ort::Session cpu_session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", cpu_so};

  Ort::IoBinding qnn_binding(qnn_session);
  qnn_binding.BindInput("X", bound_x);
  qnn_binding.BindOutput("Y", bound_y);
  Ort::IoBinding cpu_binding(cpu_session);
  cpu_binding.BindInput("X", bound_y);
  cpu_binding.BindOutput("Y", bound_z);

  for (int run = 0; run < 2; ++run) {
    for (int i = 0; i < 6; ++i) {
      x[i] = static_cast<float>(i + 1 + run);
    }
    qnn_session.Run(Ort::RunOptions{}, qnn_binding);
    cpu_session.Run(Ort::RunOptions{}, cpu_binding);
    for (int i = 0; i < 6; ++i) {
      EXPECT_NEAR(y[i], x[i] * Mul1Weight(i), 0.5f) << " run " << run << " index " << i;
      EXPECT_NEAR(z[i], y[i] * Mul1Weight(i), 0.5f) << " run " << run << " index " << i;
    }
  }
  // The QNN session bound both tensors as MEMHANDLE (the CPU session logs to the default logger).
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 4u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u);

  qnn_binding.ClearBoundInputs();
  qnn_binding.ClearBoundOutputs();
  cpu_binding.ClearBoundInputs();
  cpu_binding.ClearBoundOutputs();
}

TEST_F(QnnHTPBackendTests, host_allocation_import_consumed_by_cpu_ep) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnThenCpuOnImportedHostMemory(/*enable_shared_memory_allocator*/ false);
  RunQnnThenCpuOnImportedHostMemory(/*enable_shared_memory_allocator*/ true);
}

// Imported graph I/O on a QNN -> CPU -> QNN partitioned model: Mul and Add run on QNN, Trilu falls back to CPU EP. The
// imported X and Y bind as MEMHANDLE, while the boundary tensors ORT allocates between the partitions keep CPU memory
// and bind as clientBuf (htp_shared_memory_partition_automatic_allocations_use_cpu), with or without the shared-memory
// allocator option.
void RunPartitionedModelOnImportedHostMemory(bool enable_shared_memory_allocator) {
  ProviderOptions options = MakeHtpOptions(enable_shared_memory_allocator);
  options["enable_htp_fp16_precision"] = "1";

  const std::array<int64_t, 2> shape = {3, 3};
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [shape](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "X", TestInputDef<float>({shape[0], shape[1]}, false, std::vector<float>(9, 0.0f)));
    MakeTestInput<float>(builder, "scale", TestInputDef<float>({1}, true, std::vector<float>{2}));
    MakeTestInput<float>(builder, "bias", TestInputDef<float>({1}, true, std::vector<float>{1}));
    builder.AddNode("qnn_mul", "Mul", {"X", "scale"}, {"qnn_intermediate"}, kOnnxDomain);
    builder.AddNode("cpu_trilu", "Trilu", {"qnn_intermediate"}, {"cpu_intermediate"}, kOnnxDomain);
    builder.AddNode("qnn_add", "Add", {"cpu_intermediate", "bias"}, {"Y"}, kOnnxDomain);
    builder.MakeOutput("Y");
  });

  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);
  so.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);
  ASSERT_NE(registered_ep_device, nullptr);

  HostImport import{registered_ep_device.get()};
  ASSERT_TRUE(import.CanImport());
  Ort::Value bound_x{nullptr};
  Ort::Value bound_y{nullptr};
  float* x = import.ImportFloatTensor(shape, bound_x);
  float* y = import.ImportFloatTensor(shape, bound_y);
  ASSERT_TRUE(x != nullptr && y != nullptr) << import.LastError();

  Ort::Session session{*ort_env, model->model_data.data(), model->model_data.size(), so};

  // Two QNN partitions around one CPU node, so the run crosses QNN -> CPU -> QNN.
  size_t qnn_partition_count = 0;
  size_t cpu_node_count = 0;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    const auto ep_name = subgraph.GetEpName();
    if (ep_name == kQnnExecutionProvider) {
      ++qnn_partition_count;
    }
    for (const auto& node : subgraph.GetNodes()) {
      if (node.GetName() == "cpu_trilu") {
        ASSERT_EQ(ep_name, kCpuExecutionProvider);
        ++cpu_node_count;
      } else {
        ASSERT_EQ(ep_name, kQnnExecutionProvider) << node.GetName();
      }
    }
  }
  ASSERT_EQ(qnn_partition_count, 2u);
  ASSERT_EQ(cpu_node_count, 1u);

  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  constexpr int kRuns = 3;
  for (int run = 0; run < kRuns; ++run) {
    for (int i = 0; i < 9; ++i) {
      x[i] = static_cast<float>(i + 1 + run);
    }
    session.Run(Ort::RunOptions{}, binding);
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        const int i = row * 3 + col;
        const float expected = (col >= row ? x[i] * 2.0f : 0.0f) + 1.0f;  // Trilu keeps the upper triangle
        EXPECT_NEAR(y[i], expected, 0.1f) << " run " << run << " index " << i;
      }
    }
  }

  // Per run, the first partition binds X (MEMHANDLE) and its output to Trilu (clientBuf), and the second binds Trilu's
  // output (clientBuf) and Y (MEMHANDLE). With the allocator option on, each partition warns once about its clientBuf
  // boundary tensor; with it off, plain CPU memory is the expected path and nothing warns.
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), static_cast<size_t>(2 * kRuns));
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), static_cast<size_t>(2 * kRuns));
  EXPECT_EQ(capture.CountContaining(kLogSubstrFallbackWarning), enable_shared_memory_allocator ? 2u : 0u);
  // At most one registration per import; later runs reuse it. (Registration logs go to the backend manager's logger,
  // which may not be the session logger, so this only guards against re-registration.)
  EXPECT_LE(capture.CountContaining(kLogSubstrImportedRegistration), 2u);

  binding.ClearBoundInputs();
  binding.ClearBoundOutputs();
}

TEST_F(QnnHTPBackendTests, host_allocation_import_partitioned_model_with_cpu_fallback) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunPartitionedModelOnImportedHostMemory(/*enable_shared_memory_allocator*/ false);
  RunPartitionedModelOnImportedHostMemory(/*enable_shared_memory_allocator*/ true);
}

// Reuse of one registration across graph ports: in one QNN context, run 0 binds X at buffer A and Y at buffer B, and
// run 1 swaps them, so each buffer's registration (made for one port) is executed with the other port.
TEST_F(QnnHTPBackendTests, host_allocation_import_buffer_rebound_to_other_port) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);
  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);
  ASSERT_NE(registered_ep_device, nullptr);

  HostImport import{registered_ep_device.get()};
  ASSERT_TRUE(import.CanImport());
  const std::array<int64_t, 2> shape = {3, 2};
  Ort::Value a{nullptr};
  Ort::Value b{nullptr};
  float* a_data = import.ImportFloatTensor(shape, a);
  float* b_data = import.ImportFloatTensor(shape, b);
  ASSERT_TRUE(a_data != nullptr && b_data != nullptr) << import.LastError();

  Ort::Session session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", so};
  for (int run = 0; run < 2; ++run) {
    float* in = run == 0 ? a_data : b_data;
    float* out = run == 0 ? b_data : a_data;
    for (int i = 0; i < 6; ++i) {
      in[i] = static_cast<float>(i + 1 + run);
    }
    Ort::IoBinding binding(session);
    binding.BindInput("X", run == 0 ? a : b);
    binding.BindOutput("Y", run == 0 ? b : a);
    session.Run(Ort::RunOptions{}, binding);
    for (int i = 0; i < 6; ++i) {
      EXPECT_NEAR(out[i], in[i] * Mul1Weight(i), 0.5f) << " run " << run << " index " << i;
    }
    binding.ClearBoundInputs();
    binding.ClearBoundOutputs();
  }
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 4u);
  EXPECT_EQ(capture.CountContaining(kLogSubstrClientBuf), 0u);
}

// Plain malloc buffers that are not imported keep the copy (clientBuf) path.
TEST_F(QnnHTPBackendTests, host_allocation_not_imported_uses_clientbuf) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  ProviderOptions options = MakeHtpOptions(/*enable_shared_memory*/ false);
  LogCapture capture;
  Ort::SessionOptions so;
  AttachQnnTestLogCapture(so, capture);
  RegisteredEpDeviceUniquePtr registered_ep_device;
  RegisterQnnHtpSharedMemoryEp(registered_ep_device, so, options);
  Ort::Session session{*ort_env, ORT_MODEL_FOLDER "mul_1.onnx", so};

  const std::array<int64_t, 2> shape = {3, 2};
  std::array<float, 6> input = {1, 2, 3, 4, 5, 6};
  std::array<float, 6> output{};
  auto cpu_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value bound_x = Ort::Value::CreateTensor(cpu_info, input.data(), input.size(), shape.data(), shape.size());
  Ort::Value bound_y = Ort::Value::CreateTensor(cpu_info, output.data(), output.size(), shape.data(), shape.size());
  Ort::IoBinding binding(session);
  binding.BindInput("X", bound_x);
  binding.BindOutput("Y", bound_y);
  session.Run(Ort::RunOptions{}, binding);

  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_NEAR(output[i], input[i] * Mul1Weight(static_cast<int>(i)), 0.5f);
  }
  EXPECT_EQ(capture.CountContaining(kLogSubstrMemHandle), 0u);
  EXPECT_GE(capture.CountContaining(kLogSubstrClientBuf), 2u);
}
#endif  // defined(_WIN32)

#endif  // !defined(ORT_MINIMAL_BUILD) && !BUILD_QNN_EP_STATIC_LIB && ARM64

}  // namespace test
}  // namespace onnxruntime
