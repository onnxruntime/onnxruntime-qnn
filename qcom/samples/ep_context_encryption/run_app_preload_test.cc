// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#define ORT_API_MANUAL_INIT
#define main RunAppMain
#include "run_app.cc"
#undef main
#undef ORT_API_MANUAL_INIT

#if ORT_API_VERSION >= 28

namespace {

constexpr char kResourceName[] = "model_qnn.bin";

struct MockSession {
  OrtReadNamedBufferFunc read = nullptr;
  void* read_state = nullptr;
  bool request_buffer = false;
  bool created = false;
} mock_session;

OrtStatus* ORT_API_CALL SetReadCallback(OrtSessionOptions*, OrtReadNamedBufferFunc read, void* state) noexcept {
  mock_session.read = read;
  mock_session.read_state = state;
  return nullptr;
}

OrtStatus* ORT_API_CALL CreateMockSession(const OrtEnv*, const ORTCHAR_T*, const OrtSessionOptions*,
                                          OrtSession** out) noexcept {
  const OrtApi& api = Ort::GetApi();
  if (mock_session.read != ReadPending || !mock_session.read_state) {
    return api.CreateStatus(ORT_FAIL, "expected preload callback");
  }
  if (mock_session.request_buffer) {
    OrtAllocator* allocator = nullptr;
    if (auto* status = api.GetAllocatorWithDefaultOptions(&allocator)) return status;
    void* buffer = nullptr;
    size_t size = 0;
    if (auto* status = mock_session.read(mock_session.read_state, kResourceName, allocator, &buffer, &size)) {
      return status;
    }
    if (!buffer) return api.CreateStatus(ORT_FAIL, "expected plaintext buffer");
    allocator->Free(allocator, buffer);
    if (size == 0) return api.CreateStatus(ORT_FAIL, "expected nonempty plaintext");
  } else {
    const auto& pending = *static_cast<const PendingRead*>(mock_session.read_state);
    if (!pending.result.valid()) return api.CreateStatus(ORT_FAIL, "expected a preload worker");
    // Force the producer to finish before Session returns so the old call-count check fails the test reliably.
    pending.result.wait();
  }
  *out = reinterpret_cast<OrtSession*>(&mock_session);
  mock_session.created = true;
  return nullptr;
}

OrtApi MakeMockApi() {
  OrtApi api = Ort::GetApi();
  api.RegisterExecutionProviderLibrary =
      [](OrtEnv*, const char*, const ORTCHAR_T*) noexcept -> OrtStatus* { return nullptr; };
  api.UnregisterExecutionProviderLibrary = [](OrtEnv*, const char*) noexcept -> OrtStatus* { return nullptr; };
  api.GetEpDevices = [](const OrtEnv*, const OrtEpDevice* const** devices, size_t* count) noexcept -> OrtStatus* {
    static const OrtEpDevice* const qnn_device[] = {reinterpret_cast<const OrtEpDevice*>(&mock_session)};
    *devices = qnn_device;
    *count = 1;
    return nullptr;
  };
  api.EpDevice_EpName = [](const OrtEpDevice*) { return encapp::QnnEpName(); };
  api.EpDevice_Device = [](const OrtEpDevice* device) { return reinterpret_cast<const OrtHardwareDevice*>(device); };
  api.HardwareDevice_Type = [](const OrtHardwareDevice*) { return OrtHardwareDeviceType_NPU; };
  api.SessionOptionsAppendExecutionProvider_V2 =
      [](OrtSessionOptions*, OrtEnv*, const OrtEpDevice* const*, size_t, const char* const*,
         const char* const*, size_t) noexcept -> OrtStatus* { return nullptr; };
  api.GetExperimentalFunction = [](const char* name) noexcept -> OrtExperimentalFnPtr {
    if (std::strcmp(name, kOrtExperimental_OrtApi_SessionOptions_SetEpContextDataReadFunc_SinceV28_FnName) == 0) {
      return reinterpret_cast<OrtExperimentalFnPtr>(SetReadCallback);
    }
    return nullptr;
  };
  api.CreateSession = CreateMockSession;
  api.ReleaseSession = [](OrtSession*) {};
  api.SessionGetOutputCount = [](const OrtSession*, size_t* count) noexcept -> OrtStatus* {
    *count = 1;
    return nullptr;
  };
  return api;
}

bool CheckInitOnly(char* program, char* cipher, bool request_buffer, int expected_exit, const char* scenario) {
  mock_session = {};
  mock_session.request_buffer = request_buffer;
  char model[] = "mock.onnx";
  char init_only[] = "--init-only";
  char preload[] = "--preload";
  std::string resource = kResourceName;
  char* args[] = {program, model, cipher, init_only, preload, resource.data(), nullptr};

  const int exit_code = RunAppMain(6, args);
  if (!mock_session.created || exit_code != expected_exit) {
    std::fprintf(stderr, "%s: expected a successful session and exit %d, got session %s and exit %d\n",
                 scenario, expected_exit, mock_session.created ? "success" : "failure", exit_code);
    return false;
  }
  return true;
}

}  // namespace

int main(int, char** argv) {
  if (!encapp::EnsureRuntimeApiAvailable()) return 1;
  Ort::InitApi();
  const OrtApi api = MakeMockApi();
  Ort::InitApi(&api);

  // The executable itself provides readable bytes for the sample's XOR decoder.
  char missing_cipher[] = "";
  const bool unused = CheckInitOnly(argv[0], argv[0], false, 1, "unused preload");
  const bool failed = CheckInitOnly(argv[0], missing_cipher, false, 1, "unused failed preload");
  const bool consumed = CheckInitOnly(argv[0], argv[0], true, 0, "consumed preload");

  Ort::InitApi();
  return unused && failed && consumed ? 0 : 1;
}

#else

int main() { return 77; }

#endif  // ORT_API_VERSION >= 28
