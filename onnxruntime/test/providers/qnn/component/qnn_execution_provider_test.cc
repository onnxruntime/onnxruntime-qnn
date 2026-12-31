// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component-level unit tests for QnnEp (qnn_execution_provider.cc).
//
// Exercises:
//   - Constructor option parsing: backend_type, profiling_level, htp_performance_mode,
//     qnn_context_priority, htp_graph_finalization_optimization_mode, htp_arch, vtcm_mb,
//     soc_model, device_id, file-mapped weights, share-resource-optimization, embed_mode,
//     disable_cpu_ep_fallback / offload_graph_io_quantization conflict, fp16/bf16 validation,
//     enable_htp_monolithic_lstm, enable_htp_matmul_lut, json dump path warning, ep_input_graph dump,
//     ir DLC dump warnings, rpc_control_latency.
//   - Constructor early throws: prepare_only without context_cache, bf16 without soc_model,
//     bf16 with soc_model<88, fp16 without soc_model (Linux x86_64), backend_type +
//     backend_path both set.
//   - Static impl methods: GetName, GetPreferredDataLayout, ShouldConvertDataLayoutForOp.
//   - GetCompiledModelCompatibilityInfoImpl default-info empty path.
//   - ValidateCompiledModelCompatibilityInfo early-return error paths.
//   - SetDynamicOptionsImpl: prepare_only early return, kvcache_rewind without genie
//     manager, HTP perf mode on CPU backend (no-op), unsupported key error.
//   - GetHardwareDeviceIncompatibilityDetails: non-existent backend path → MISSING_DEPENDENCY.
//
// All tests run without loading any real QNN backend shared library and without
// constructing a real ORT session. QnnBackendManager::Create stores config only —
// the backend .so is loaded lazily in SetupBackend, which is never called here.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/runtime/qnn/qnn_backend_manager.h"
#include "core/providers/qnn/qnn_execution_provider.h"
#include "core/providers/qnn/qnn_provider_factory.h"
#include "core/providers/qnn/shared_context.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"

namespace onnxruntime {
namespace test {

// ---------------------------------------------------------------------------
// Internal types
// ---------------------------------------------------------------------------

struct StatusRecord {
  OrtErrorCode code;
  std::string msg;
};

struct LogRecord {
  OrtLoggingLevel severity;
  std::string message;
};

// ---------------------------------------------------------------------------
// EpStubContext
//
// Extends OrtApiStubContext (which owns the three ORT API stub tables and
// installs the initializer-query stubs) with the extra function pointers that
// QnnEpFactory and QnnEp need. session_config maps session-option keys to
// values; HasSessionConfigEntry returns 1 for keys present in the map, 0
// otherwise; GetSessionConfigEntry returns the stored value + NUL. run_config
// provides values returned by GetRunConfigEntry.
//
// Logger_GetLoggingSeverityLevel reports current_->log_severity, which the
// Ort::Logger(OrtLogger*) constructor (used in QnnEp's member-initialiser list)
// caches once. It defaults to FATAL so ORT_CXX_LOG calls short-circuit on the
// severity gate and never dereference the fake logger token — the safe default
// for EP methods invoked outside a stub scope. Tests that assert on ctor logging
// set ctx.log_severity = VERBOSE before MakeEp; the ctor's log statements then
// pass the gate and route through Logger_LogMessage, which records
// (severity, message) into log_records for ExpectLogged() assertions.
// ---------------------------------------------------------------------------
class EpStubContext : public OrtApiStubContext {
 public:
  std::unordered_map<std::string, std::string> session_config;
  std::unordered_map<std::string, std::string> run_config;

  // Captures the most recent call to DeviceEpIncompatibilityDetails_SetDetails.
  OrtDeviceEpIncompatibilityReason last_incompatibility_reason = OrtDeviceEpIncompatibility_UNKNOWN;
  int32_t last_incompatibility_error_code = -1;

  // Records every ORT_CXX_LOG emitted through this stub's Logger_LogMessage.
  std::vector<LogRecord> log_records;

  // Severity that Logger_GetLoggingSeverityLevel reports — cached once by the
  // Ort::Logger(OrtLogger*) ctor. Defaults to FATAL so that ORT_CXX_LOG calls
  // short-circuit on the severity gate and never reach Logger_LogMessage (the
  // safe default: EP methods invoked outside a stub scope, e.g. under the real
  // ORT API, then log nothing and cannot dereference the fake logger token).
  // Tests that assert on ctor logging set this to VERBOSE *before* MakeEp so the
  // ctor's log statements route through the recording sink.
  OrtLoggingLevel log_severity = ORT_LOGGING_LEVEL_FATAL;

  static thread_local EpStubContext* current_;

  EpStubContext() { InstallStubs(); }

 private:
  // Installs the EP-ctor stubs on top of the initializer-query stubs already
  // set by the OrtApiStubContext base constructor (which MakeApiPtrs() validates).
  void InstallStubs() {
    // QnnEpFactory constructs and owns a real Ort::CustomOpDomain. Keep these
    // callbacks backed by the real API so the domain can be released safely
    // after the temporary global API override is removed.
    const OrtApi* real_ort_api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    stub_ort_api.CreateCustomOpDomain = real_ort_api->CreateCustomOpDomain;
    stub_ort_api.ReleaseCustomOpDomain = real_ort_api->ReleaseCustomOpDomain;
    stub_ort_api.CustomOpDomain_Add = real_ort_api->CustomOpDomain_Add;

    // Status helpers used by RETURN_IF_NOT_NULL / error paths.
    stub_ort_api.CreateStatus = [](OrtErrorCode code, const char* msg) noexcept -> OrtStatus* {
      return reinterpret_cast<OrtStatus*>(new StatusRecord{code, msg ? msg : ""});
    };
    stub_ort_api.ReleaseStatus = [](OrtStatus* s) noexcept {
      delete reinterpret_cast<StatusRecord*>(s);
    };
    stub_ort_api.GetErrorMessage = [](const OrtStatus* s) noexcept -> const char* {
      return reinterpret_cast<const StatusRecord*>(s)->msg.c_str();
    };
    stub_ort_api.GetErrorCode = [](const OrtStatus* s) noexcept -> OrtErrorCode {
      return reinterpret_cast<const StatusRecord*>(s)->code;
    };

    // Session config entry lookup (used by GetSessionConfigEntryOrDefault).
    stub_ort_api.HasSessionConfigEntry =
        [](const OrtSessionOptions*, const char* key, int* out) noexcept -> OrtStatus* {
      auto* self = EpStubContext::current_;
      *out = (self && self->session_config.count(key)) ? 1 : 0;
      return nullptr;
    };
    stub_ort_api.GetSessionConfigEntry =
        [](const OrtSessionOptions*, const char* key, char* buf, size_t* sz) noexcept -> OrtStatus* {
      auto* self = EpStubContext::current_;
      if (self) {
        auto it = self->session_config.find(key);
        if (it != self->session_config.end()) {
          size_t needed = it->second.size() + 1;
          if (buf) std::memcpy(buf, it->second.c_str(), needed);
          *sz = needed;
          return nullptr;
        }
      }
      *sz = 1;
      if (buf) buf[0] = '\0';
      return nullptr;
    };
    stub_ort_api.GetRunConfigEntry =
        [](const OrtRunOptions*, const char* key) noexcept -> const char* {
      auto* self = EpStubContext::current_;
      if (self) {
        auto it = self->run_config.find(key);
        if (it != self->run_config.end()) {
          return it->second.c_str();
        }
      }
      return nullptr;
    };

    // Logger severity — returns current_->log_severity (default FATAL). Tests
    // that assert on ctor logging set ctx.log_severity = VERBOSE before MakeEp
    // so the Ort::Logger ctor caches VERBOSE and ctor logs reach Logger_LogMessage.
    stub_ort_api.Logger_GetLoggingSeverityLevel =
        [](const OrtLogger*, OrtLoggingLevel* out) noexcept -> OrtStatus* {
      auto* self = EpStubContext::current_;
      *out = self ? self->log_severity : ORT_LOGGING_LEVEL_FATAL;
      return nullptr;
    };

    // Logger_LogMessage — records (severity, message) into current_->log_records.
    stub_ort_api.Logger_LogMessage =
        [](const OrtLogger*, OrtLoggingLevel severity, const char* message,
           const ORTCHAR_T*, int, const char*) noexcept -> OrtStatus* {
      if (auto* self = EpStubContext::current_) {
        self->log_records.push_back({severity, message ? message : ""});
      }
      return nullptr;
    };

    // Memory info (needed by QnnEpFactory ctor).
    stub_ort_api.CreateMemoryInfo_V2 =
        [](const char*, OrtMemoryInfoDeviceType, uint32_t, int32_t,
           OrtDeviceMemoryType, size_t, OrtAllocatorType,
           OrtMemoryInfo** out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<OrtMemoryInfo*>(uintptr_t{1});
      return nullptr;
    };
    stub_ort_api.ReleaseMemoryInfo = [](OrtMemoryInfo*) noexcept {};

    // DeviceEpIncompatibilityDetails_SetDetails (ep_api, used in error paths).
    // Captures reason and error_code into current_ for test assertions.
    stub_ep_api.DeviceEpIncompatibilityDetails_SetDetails =
        [](OrtDeviceEpIncompatibilityDetails*, uint32_t reason,
           int32_t code, const char*) noexcept -> OrtStatus* {
      if (auto* self = EpStubContext::current_) {
        self->last_incompatibility_reason = static_cast<OrtDeviceEpIncompatibilityReason>(reason);
        self->last_incompatibility_error_code = code;
      }
      return nullptr;
    };
  }
};

thread_local EpStubContext* EpStubContext::current_ = nullptr;

// RAII: installs/uninstalls the thread-local current_ pointer.
class UseEpStubs {
 public:
  explicit UseEpStubs(EpStubContext& ctx) { EpStubContext::current_ = &ctx; }
  ~UseEpStubs() { EpStubContext::current_ = nullptr; }
  UseEpStubs(const UseEpStubs&) = delete;
  UseEpStubs& operator=(const UseEpStubs&) = delete;
};

// Combines UseEpStubs with OrtGlobalApiOverride so that the Ort::Logger
// constructor (called in QnnEp's member-initialiser list) routes through
// our stubbed Logger_GetLoggingSeverityLevel.
class UseGlobalEpStubs {
 public:
  explicit UseGlobalEpStubs(EpStubContext& ctx)
      : use_stubs_(ctx), global_override_(&ctx.stub_ort_api) {}

 private:
  UseEpStubs use_stubs_;
  OrtGlobalApiOverride global_override_;
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Fake opaque token — never dereferenced; used where a non-null OrtLogger*
// or OrtSessionOptions* is required as an opaque handle.
static constexpr uintptr_t kFakeToken = 0x1;

// Returns "ep.qnnexecutionprovider." + key — the prefix added by
// FormatEPConfigKey("QNNExecutionProvider").
static std::string EPKey(const std::string& key) {
  return "ep.qnnexecutionprovider." + key;
}

static std::unique_ptr<QnnEpFactory> MakeFactory(EpStubContext& ctx) {
  // Keep the stub API active while the factory queries the default logger.
  // Custom-op-domain callbacks in EpStubContext are forwarded to the real
  // API, so the factory's owned domains retain a valid lifetime after this
  // helper returns.
  UseGlobalEpStubs use(ctx);
  return std::make_unique<QnnEpFactory>("QNNExecutionProvider", ctx.MakeApiPtrs());
}

// Constructs a QnnEp using factory and ctx.session_config.
// Returns the unique_ptr on success; propagates any exception to the caller.
static std::unique_ptr<QnnEp> MakeEp(QnnEpFactory& factory, EpStubContext& ctx) {
  UseGlobalEpStubs use(ctx);
  auto* fake_session_opts = reinterpret_cast<OrtSessionOptions*>(kFakeToken);
  auto* fake_logger = reinterpret_cast<OrtLogger*>(kFakeToken);
  return std::make_unique<QnnEp>(factory, "QNNExecutionProvider",
                                 *fake_session_opts, fake_logger);
}

// Asserts that ctx.log_records contains at least one entry at the given
// severity whose message contains substr. On failure prints all captured
// records to aid debugging.
static void ExpectLogged(const EpStubContext& ctx, OrtLoggingLevel severity,
                         const std::string& substr) {
  for (const auto& rec : ctx.log_records) {
    if (rec.severity == severity && rec.message.find(substr) != std::string::npos) {
      return;
    }
  }
  std::string dump;
  for (const auto& rec : ctx.log_records) {
    dump += "\n  [sev=" + std::to_string(rec.severity) + "] " + rec.message;
  }
  ADD_FAILURE() << "No log at severity " << severity << " containing \"" << substr
                << "\". Captured records:" << dump;
}

namespace {

// Exposes private members for focused component coverage without changing
// QnnEp's production interface. Access checking does not apply to the member
// named by an explicit-instantiation template argument (C++17 [temp.spec]/6).
template <typename Tag, typename Tag::type Member>
struct QnnEpPrivateMember {
  friend typename Tag::type GetQnnEpPrivateMember(Tag) { return Member; }
};

struct GetPerThreadHtpPowerConfigsTag {
  using type = void (QnnEp::*)(qnn::PerThreadHtpPowerConfigs_t&, const OrtRunOptions*);
  friend type GetQnnEpPrivateMember(GetPerThreadHtpPowerConfigsTag);
};

template struct QnnEpPrivateMember<GetPerThreadHtpPowerConfigsTag,
                                   &QnnEp::GetPerThreadHtpPowerConfigs>;

struct GetModelSettingsTag {
  using type = qnn::ModelSettings QnnEp::*;
  friend type GetQnnEpPrivateMember(GetModelSettingsTag);
};

template struct QnnEpPrivateMember<GetModelSettingsTag, &QnnEp::model_settings_>;

const qnn::ModelSettings& GetModelSettingsForTest(const QnnEp& ep) {
  return ep.*GetQnnEpPrivateMember(GetModelSettingsTag{});
}

struct GetHtpPowerConfigIdTag {
  using type = bool (QnnEp::*)(uint32_t&);
  friend type GetQnnEpPrivateMember(GetHtpPowerConfigIdTag);
};
template struct QnnEpPrivateMember<GetHtpPowerConfigIdTag, &QnnEp::GetHtpPowerConfigId>;

bool GetHtpPowerConfigIdForTest(QnnEp& ep, uint32_t& id) {
  return (ep.*GetQnnEpPrivateMember(GetHtpPowerConfigIdTag{}))(id);
}

void GetPerThreadHtpPowerConfigsForTest(
    QnnEp& ep, qnn::PerThreadHtpPowerConfigs_t& configs,
    const OrtRunOptions* run_options) {
  (ep.*GetQnnEpPrivateMember(GetPerThreadHtpPowerConfigsTag{}))(configs, run_options);
}

#if defined(_WIN32) && QNN_ARCH_ARM64
struct GraphPrepareThreadsTag {
  using type = uint8_t QnnEp::*;
  friend type GetQnnEpPrivateMember(GraphPrepareThreadsTag);
};

template struct QnnEpPrivateMember<GraphPrepareThreadsTag, &QnnEp::num_graph_prepare_threads_>;

uint8_t GetGraphPrepareThreadsForTest(const QnnEp& ep) {
  return ep.*GetQnnEpPrivateMember(GraphPrepareThreadsTag{});
}
#endif

struct PerSocHtpGraphConfigsTag {
  using type = std::vector<qnn::HtpGraphConfigs_t> QnnEp::*;
  friend type GetQnnEpPrivateMember(PerSocHtpGraphConfigsTag);
};

template struct QnnEpPrivateMember<PerSocHtpGraphConfigsTag,
                                   &QnnEp::htp_graph_configs_per_soc_>;

const std::vector<qnn::HtpGraphConfigs_t>& GetPerSocHtpGraphConfigsForTest(const QnnEp& ep) {
  return ep.*GetQnnEpPrivateMember(PerSocHtpGraphConfigsTag{});
}

}  // namespace

// ---------------------------------------------------------------------------
// Test fixture
// ---------------------------------------------------------------------------

class QnnUnit_ExecutionProviderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Reset the SharedContext singleton's shared QnnBackendManager so that
    // tests that modify it don't interfere with each other.
    ResetSharedBackendManagerForTest();
  }
  void TearDown() override {
    ResetSharedBackendManagerForTest();
  }
};

// ===========================================================================
// Group 1: Default construction (sanity check)
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, DefaultCtor_Succeeds) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  ASSERT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, BeforeBackendSetup_NoPowerIdAndOutputUntouched) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  uint32_t id = 123;
  EXPECT_FALSE(GetHtpPowerConfigIdForTest(*ep, id));
  EXPECT_EQ(id, 123u);
}

TEST_F(QnnUnit_ExecutionProviderTest, BeforeBackendSetup_RunCallbacksAreNoOps) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  ASSERT_NE(ep->OnRunStart, nullptr);
  ASSERT_NE(ep->OnRunEnd, nullptr);
  UseGlobalEpStubs use(ctx);
  EXPECT_EQ(ep->OnRunStart(ep.get(), reinterpret_cast<const OrtRunOptions*>(kFakeToken)), nullptr);
  EXPECT_EQ(ep->OnRunEnd(ep.get(), reinterpret_cast<const OrtRunOptions*>(kFakeToken), false), nullptr);
}

TEST_F(QnnUnit_ExecutionProviderTest, CreateAllocator_NullMemoryInfo_ReturnsNullAllocator) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  OrtAllocator* allocator = reinterpret_cast<OrtAllocator*>(kFakeToken);
  EXPECT_EQ(ep_ptr->CreateAllocator(ep_ptr, nullptr, &allocator), nullptr);
  EXPECT_EQ(allocator, nullptr);
}

// ===========================================================================
// Group 2: GetNameImpl
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, GetName_ReturnsEpName) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());
  const char* name = ep_ptr->GetName(ep_ptr);
  EXPECT_STREQ(name, "QNNExecutionProvider");
}

// ===========================================================================
// Group 3: GetPreferredDataLayout / ShouldConvertDataLayoutForOp
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, GetPreferredDataLayout_ReturnsNHWC) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  OrtEpDataLayout layout = OrtEpDataLayout::OrtEpDataLayout_NCHW;
  OrtStatus* s = ep_ptr->GetPreferredDataLayout(ep_ptr, &layout);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(layout, OrtEpDataLayout::OrtEpDataLayout_NHWC);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShouldConvertDataLayout_Upsample_Returns1) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  int should_convert = -1;
  OrtStatus* s = ep_ptr->ShouldConvertDataLayoutForOp(
      ep_ptr, "", "Upsample",
      OrtEpDataLayout::OrtEpDataLayout_NHWC, &should_convert);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(should_convert, 1);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShouldConvertDataLayout_GroupNormalization_Returns1) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  int should_convert = -1;
  OrtStatus* s = ep_ptr->ShouldConvertDataLayoutForOp(
      ep_ptr, "", "GroupNormalization",
      OrtEpDataLayout::OrtEpDataLayout_NHWC, &should_convert);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(should_convert, 1);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShouldConvertDataLayout_RoiAlign_Returns1) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  int should_convert = -1;
  OrtStatus* s = ep_ptr->ShouldConvertDataLayoutForOp(
      ep_ptr, "", "RoiAlign",
      OrtEpDataLayout::OrtEpDataLayout_NHWC, &should_convert);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(should_convert, 1);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShouldConvertDataLayout_LpPool_Returns1) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  int should_convert = -1;
  OrtStatus* s = ep_ptr->ShouldConvertDataLayoutForOp(
      ep_ptr, "", "LpPool",
      OrtEpDataLayout::OrtEpDataLayout_NHWC, &should_convert);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(should_convert, 1);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShouldConvertDataLayout_ConvInteger_Returns0) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  int should_convert = -1;
  OrtStatus* s = ep_ptr->ShouldConvertDataLayoutForOp(
      ep_ptr, "", "ConvInteger",
      OrtEpDataLayout::OrtEpDataLayout_NHWC, &should_convert);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(should_convert, 0);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShouldConvertDataLayout_UnknownOp_ReturnsNeg1) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  int should_convert = 42;
  OrtStatus* s = ep_ptr->ShouldConvertDataLayoutForOp(
      ep_ptr, "", "UnknownOp",
      OrtEpDataLayout::OrtEpDataLayout_NHWC, &should_convert);
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(should_convert, -1);
}

// ===========================================================================
// Group 4: Constructor — backend_type option branches
// ===========================================================================
//
// Assertion strength (Groups 4-7): QnnEp exposes no public getter for parsed
// constructor options. Options whose only effect is a log line are asserted via
// the EpStubContext log sink — `_Logs{Error,Warning,Info,Verbose}` tests call
// ExpectLogged() to verify the exact severity + message. Early throws are
// asserted with EXPECT_THROW (Group 8); error codes in Groups 10-12. The
// remaining `_Succeeds` tests exercise a parse branch whose result is neither
// logged nor otherwise observable through the public surface (parsing into a
// private member with no log), so they can only assert that construction does
// not throw — a deliberate component-level plateau, since adding a getter purely
// for tests would break EP encapsulation.

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BackendTypeGenie_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("backend_type")] = "genie";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BackendTypeHtp_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("backend_type")] = "htp";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BackendTypeSaver_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("backend_type")] = "saver";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BackendTypeIr_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("backend_type")] = "ir";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BackendTypeInvalid_LogsError) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("backend_type")] = "totally_invalid_backend";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR, "Failed to parse 'backend_type' value.");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BackendTypeAndPathBothSet_Throws) {
  EpStubContext ctx;
  ctx.session_config[EPKey("backend_type")] = "cpu";
  ctx.session_config[EPKey("backend_path")] = "/some/path/libQnn.so";
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}

// ===========================================================================
// Group 5: Constructor — profiling, HTP performance mode, context priority
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_ProfilingLevelInvalid_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("profiling_level")] = "not_a_level";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_ProfilingFilePath_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("profiling_level")] = "basic";
  ctx.session_config[EPKey("profiling_file_path")] = "/tmp/qnn_perf.json";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpPerformanceModeInvalid_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_performance_mode")] = "ultra_extreme_turbo";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_ContextPriorityInvalid_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("qnn_context_priority")] = "not_a_priority";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

// ---------------------------------------------------------------------------
// Parameterized: constructor accepts each valid enum value for an option
// (htp_performance_mode, qnn_context_priority, htp_arch) without throwing.
// Invalid values are covered by the dedicated TEST_F cases above / below.
// ---------------------------------------------------------------------------
class QnnUnit_EpCtorValidOptionTest
    : public QnnUnit_ExecutionProviderTest,
      public ::testing::WithParamInterface<std::pair<std::string, std::string>> {};

TEST_P(QnnUnit_EpCtorValidOptionTest, Ctor_ValidOptionValue_Succeeds) {
  const auto& [key, value] = GetParam();
  EpStubContext ctx;
  ctx.session_config[EPKey(key)] = value;
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

// Uses the option value as the test-name suffix (values are valid name fragments).
static std::string OptionValueSuffix(
    const ::testing::TestParamInfo<std::pair<std::string, std::string>>& info) {
  return info.param.second;
}

INSTANTIATE_TEST_SUITE_P(
    HtpPerformanceMode, QnnUnit_EpCtorValidOptionTest,
    ::testing::Values(
        std::make_pair("htp_performance_mode", "balanced"),
        std::make_pair("htp_performance_mode", "default"),
        std::make_pair("htp_performance_mode", "high_performance"),
        std::make_pair("htp_performance_mode", "high_power_saver"),
        std::make_pair("htp_performance_mode", "low_balanced"),
        std::make_pair("htp_performance_mode", "low_power_saver"),
        std::make_pair("htp_performance_mode", "power_saver")),
    OptionValueSuffix);

INSTANTIATE_TEST_SUITE_P(
    QnnContextPriority, QnnUnit_EpCtorValidOptionTest,
    ::testing::Values(
        std::make_pair("qnn_context_priority", "normal_low"),
        std::make_pair("qnn_context_priority", "normal"),
        std::make_pair("qnn_context_priority", "low"),
        std::make_pair("qnn_context_priority", "normal_high"),
        std::make_pair("qnn_context_priority", "high_plus"),
        std::make_pair("qnn_context_priority", "critical"),
        std::make_pair("qnn_context_priority", "critical_plus")),
    OptionValueSuffix);

INSTANTIATE_TEST_SUITE_P(
    HtpArch, QnnUnit_EpCtorValidOptionTest,
    ::testing::Values(
        std::make_pair("htp_arch", "68"),
        std::make_pair("htp_arch", "69"),
        std::make_pair("htp_arch", "73"),
        std::make_pair("htp_arch", "75"),
        std::make_pair("htp_arch", "81")),
    OptionValueSuffix);

// ===========================================================================
// Group 6: Constructor — HTP graph finalization opt mode, HTP architecture
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpFinalizationOptMode1_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_graph_finalization_optimization_mode")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpFinalizationOptModeInvalid_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_graph_finalization_optimization_mode")] = "99";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpArchInvalid_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("htp_arch")] = "999";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Invalid HTP architecture: 999");
}

// ===========================================================================
// Group 7: Constructor — misc option branches
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_VtcmNegative_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("vtcm_mb")] = "-5";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Invalid vtcm_mb: -5 will be skipped");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_VtcmPositive_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("vtcm_mb")] = "8";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_RpcControlLatencyNonZero_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("rpc_control_latency")] = "100";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

#if defined(_WIN32) && QNN_ARCH_ARM64
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphPrepareThreadsRejectsNonNumericValues) {
  EpStubContext default_ctx;
  auto default_factory = MakeFactory(default_ctx);
  auto default_ep = MakeEp(*default_factory, default_ctx);
  const auto default_threads = GetGraphPrepareThreadsForTest(*default_ep);
  constexpr std::array<const char*, 5> invalid_values = {"abc", "12abc", " 4", "+4", "-4"};

  for (const char* invalid_value : invalid_values) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("num_graph_prepare_threads")] = invalid_value;
    auto factory = MakeFactory(ctx);
    std::unique_ptr<QnnEp> ep;

    ASSERT_NO_THROW(ep = MakeEp(*factory, ctx));
    ASSERT_NE(ep, nullptr);
    EXPECT_EQ(GetGraphPrepareThreadsForTest(*ep), default_threads);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
                 "num_graph_prepare_threads must be a positive number");
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 "Using default number threads for graph prepare: " + std::to_string(default_threads));
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphPrepareThreadsRejectsZeroAndLeadingZeroValues) {
  EpStubContext default_ctx;
  auto default_factory = MakeFactory(default_ctx);
  auto default_ep = MakeEp(*default_factory, default_ctx);
  const auto default_threads = GetGraphPrepareThreadsForTest(*default_ep);

  for (const char* invalid_value : {"0", "04"}) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("num_graph_prepare_threads")] = invalid_value;
    auto factory = MakeFactory(ctx);
    std::unique_ptr<QnnEp> ep;

    ASSERT_NO_THROW(ep = MakeEp(*factory, ctx));
    ASSERT_NE(ep, nullptr);
    EXPECT_EQ(GetGraphPrepareThreadsForTest(*ep), default_threads);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
                 "num_graph_prepare_threads cannot be 0 or start with 0");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphPrepareThreadsRejectsOverflowAndOutOfRangeValues) {
  EpStubContext default_ctx;
  auto default_factory = MakeFactory(default_ctx);
  auto default_ep = MakeEp(*default_factory, default_ctx);
  const auto default_threads = GetGraphPrepareThreadsForTest(*default_ep);
  constexpr std::array<const char*, 3> invalid_values = {"256", "2147483648", "9223372036854775808"};

  for (const char* invalid_value : invalid_values) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("num_graph_prepare_threads")] = invalid_value;
    auto factory = MakeFactory(ctx);
    std::unique_ptr<QnnEp> ep;

    ASSERT_NO_THROW(ep = MakeEp(*factory, ctx));
    ASSERT_NE(ep, nullptr);
    EXPECT_EQ(GetGraphPrepareThreadsForTest(*ep), default_threads);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "is outside of the allowable range");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphPrepareThreadsAcceptsValidValues) {
  for (const char* valid_value : {"1", "4"}) {
    SCOPED_TRACE(valid_value);
    if (std::string_view(valid_value) == "4" &&
        std::thread::hardware_concurrency() != 0 && std::thread::hardware_concurrency() < 4) {
      continue;  // Four threads exceed the supported range on this device.
    }

    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("num_graph_prepare_threads")] = valid_value;
    auto factory = MakeFactory(ctx);
    auto ep = MakeEp(*factory, ctx);

    EXPECT_EQ(GetGraphPrepareThreadsForTest(*ep), valid_value[0] - '0');
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 std::string("User specified num_graph_prepare_threads: ") + valid_value);
  }
}
#endif  // defined(_WIN32) && QNN_ARCH_ARM64

#if defined(__linux__) && !defined(__aarch64__)
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_InferenceWithoutRpcmem_ThrowsWhenHtpSharedMemoryEnabled) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_shared_memory_allocator")] = "1";
  auto factory = MakeFactory(ctx);

  try {
    auto ep = MakeEp(*factory, ctx);
    FAIL() << "Expected missing RPCMEM to reject an inference session that explicitly enables HTP shared memory.";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string{e.what()}.find("Unable to load RPCMEM for HTP shared memory allocator"),
              std::string::npos);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_ContextGenerationWithoutRpcmem_PreservesSharedMemoryGraphContract) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config["ep.context_enable"] = "1";
  ctx.session_config[EPKey("enable_htp_shared_memory_allocator")] = "1";
  auto factory = MakeFactory(ctx);

  auto ep = MakeEp(*factory, ctx);

  ExpectLogged(ctx, ORT_LOGGING_LEVEL_INFO,
               "the HTP shared memory allocator will be disabled as no allocations are expected to be made");

  auto* ep_ptr = static_cast<OrtEp*>(ep.get());
  EXPECT_EQ(ep_ptr->GetDefaultMemoryDevice, nullptr);
}
#endif

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SharedBackendManagerWithDifferentAllocatorMode_Throws) {
  EpStubContext owner_ctx;
  owner_ctx.session_config[EPKey("htp_share_resource_optimization")] = "1";
  auto owner_factory = MakeFactory(owner_ctx);
  auto owner_ep = MakeEp(*owner_factory, owner_ctx);

  // The host-only test cannot load RPCMEM to create a real HTP_SHARED owner.
  // Set the shared manager's mode directly to emulate an existing opted-in
  // session before constructing a second session that requests NONE.
  ASSERT_TRUE(SetSharedBackendManagerAllocatorForTest(qnn::QnnAllocatorType::HTP_SHARED));

  EpStubContext consumer_ctx;
  consumer_ctx.session_config[EPKey("htp_share_resource_optimization")] = "1";
  auto consumer_factory = MakeFactory(consumer_ctx);

  try {
    auto consumer_ep = MakeEp(*consumer_factory, consumer_ctx);
    FAIL() << "Expected an incompatible shared allocator mode to be rejected.";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string{e.what()}.find("Cannot share QNN backend manager"), std::string::npos);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpSharedResourceOptimizationInvalid_Throws) {
  for (const char* invalid_value : {"-1", "3", "abc", "1abc", "+1", " 1", "99999999999999999999999999999999999999"}) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("htp_share_resource_optimization")] = invalid_value;
    auto factory = MakeFactory(ctx);
    EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
                 "Invalid htp_share_resource_optimization: only 0, 1 or 2 are allowed.");
    EXPECT_FALSE(SetSharedBackendManagerAllocatorForTest(qnn::QnnAllocatorType::NONE));
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpSharedResourceOptimizationDefault_DisablesSharing) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE, "htp_share_resource_optimization: 0");
  EXPECT_FALSE(SetSharedBackendManagerAllocatorForTest(qnn::QnnAllocatorType::NONE));
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpSharedResourceOptimizationLevels_Succeed) {
  for (const char* level : {"", "0", "1", "2"}) {
    SCOPED_TRACE(level);
    ResetSharedBackendManagerForTest();
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("htp_share_resource_optimization")] = level;
    ctx.session_config[EPKey("enable_vtcm_backup_buffer_sharing")] = "";
    auto factory = MakeFactory(ctx);
    auto ep = MakeEp(*factory, ctx);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 std::string("htp_share_resource_optimization: ") + (std::string(level).empty() ? "0" : level));
    EXPECT_EQ(SetSharedBackendManagerAllocatorForTest(qnn::QnnAllocatorType::NONE),
              !std::string(level).empty() && std::string(level) != "0");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpSharedResourceOptimizationWithLegacyOption_Throws) {
  for (const char* level : {"0", "1", "2", "abc"}) {
    for (const char* legacy_value : {"0", "1"}) {
      SCOPED_TRACE(level);
      SCOPED_TRACE(legacy_value);
      EpStubContext ctx;
      ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
      ctx.session_config[EPKey("htp_share_resource_optimization")] = level;
      ctx.session_config[EPKey("enable_vtcm_backup_buffer_sharing")] = legacy_value;
      auto factory = MakeFactory(ctx);
      EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
      ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
                   "Only one of 'enable_vtcm_backup_buffer_sharing' and 'htp_share_resource_optimization' should be set. "
                   "Please choose one option.");
      EXPECT_FALSE(SetSharedBackendManagerAllocatorForTest(qnn::QnnAllocatorType::NONE));
    }
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableVtcmBackupBufferSharing_Succeeds) {
  for (const char* legacy_value : {"0", "1", "abc"}) {
    SCOPED_TRACE(legacy_value);
    ResetSharedBackendManagerForTest();
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("enable_vtcm_backup_buffer_sharing")] = legacy_value;
    ctx.session_config[EPKey("htp_share_resource_optimization")] = "";
    auto factory = MakeFactory(ctx);
    auto ep = MakeEp(*factory, ctx);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 std::string("htp_share_resource_optimization: ") + (std::string(legacy_value) == "1" ? "1" : "0"));
    EXPECT_EQ(SetSharedBackendManagerAllocatorForTest(qnn::QnnAllocatorType::NONE),
              std::string(legacy_value) == "1");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_DeviceIdNegative_LogsError) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("device_id")] = "-1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
               "Ignoring malformed ep.qnnexecutionprovider.device_id: -1");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelNegative_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("soc_model")] = "-1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Unrecognized soc_model '-1'.");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_Uint32OptionsRejectMalformedValues) {
  constexpr std::array<const char*, 6> invalid_values = {
      "abc", "12abc", " 10", "+10", "-1", "4294967296"};
  constexpr std::array<const char*, 2> option_names = {"device_id", "rpc_control_latency"};

  for (const char* option_name : option_names) {
    for (const char* invalid_value : invalid_values) {
      SCOPED_TRACE(std::string(option_name) + "=" + invalid_value);
      EpStubContext ctx;
      ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
      ctx.session_config[EPKey(option_name)] = invalid_value;
      auto factory = MakeFactory(ctx);

      EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
      ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
                   "Ignoring malformed " + EPKey(option_name) + ": " + invalid_value);
    }
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_VtcmRejectsMalformedAndInt32OverflowValues) {
  constexpr std::array<const char*, 6> invalid_values = {
      "abc", "12abc", " 10", "+10", "-1", "2147483648"};

  for (const char* invalid_value : invalid_values) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("vtcm_mb")] = invalid_value;
    auto factory = MakeFactory(ctx);

    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
                 std::string("Invalid vtcm_mb: ") + invalid_value + " will be skipped");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelRejectsMalformedAndUint32OverflowValues) {
  constexpr std::array<const char*, 6> invalid_values = {
      "abc", "12abc", " 10", "+10", "-1", "4294967296"};

  for (const char* invalid_value : invalid_values) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("soc_model")] = invalid_value;
    auto factory = MakeFactory(ctx);

    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
                 std::string("Unrecognized soc_model '") + invalid_value + "'.");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_IntegerOptionsAcceptTargetTypeMaximum) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("device_id")] = "4294967295";
  ctx.session_config[EPKey("rpc_control_latency")] = "4294967295";
  ctx.session_config[EPKey("soc_model")] = "4294967295";
  ctx.session_config[EPKey("vtcm_mb")] = "2147483647";
  auto factory = MakeFactory(ctx);

  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  for (const auto& rec : ctx.log_records) {
    EXPECT_EQ(rec.message.find("Ignoring malformed"), std::string::npos) << rec.message;
    EXPECT_EQ(rec.message.find("Invalid vtcm_mb"), std::string::npos) << rec.message;
    EXPECT_EQ(rec.message.find("Unrecognized soc_model"), std::string::npos) << rec.message;
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, RunOptions_RpcLatencyRejectsMalformedValuesAndUsesSessionDefault) {
  constexpr std::array<const char*, 6> invalid_values = {
      "abc", "12abc", " 10", "+10", "-1", "4294967296"};

  for (const char* invalid_value : invalid_values) {
    SCOPED_TRACE(invalid_value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("rpc_control_latency")] = "123";
    ctx.run_config["qnn.rpc_control_latency"] = invalid_value;
    auto factory = MakeFactory(ctx);
    auto ep = MakeEp(*factory, ctx);
    qnn::PerThreadHtpPowerConfigs_t configs;
    auto* fake_run_options = reinterpret_cast<OrtRunOptions*>(kFakeToken);

    {
      UseGlobalEpStubs use(ctx);
      GetPerThreadHtpPowerConfigsForTest(*ep, configs, fake_run_options);
    }

    ASSERT_TRUE(configs.rpc_control_latency.has_value());
    EXPECT_EQ(configs.rpc_control_latency.value(), 123u);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
                 std::string("Invalid rpc_control_latency: '") + invalid_value + "'. Ignoring.");
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, RunOptions_RpcLatencyAcceptsUint32Maximum) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("rpc_control_latency")] = "123";
  ctx.run_config["qnn.rpc_control_latency"] = "4294967295";
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  qnn::PerThreadHtpPowerConfigs_t configs;
  auto* fake_run_options = reinterpret_cast<OrtRunOptions*>(kFakeToken);

  {
    UseGlobalEpStubs use(ctx);
    GetPerThreadHtpPowerConfigsForTest(*ep, configs, fake_run_options);
  }

  ASSERT_TRUE(configs.rpc_control_latency.has_value());
  EXPECT_EQ(configs.rpc_control_latency.value(), 4294967295u);
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpFP16PrecisionInvalid_LogsVerbose) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("enable_htp_fp16_precision")] = "invalid";
  // Invalid value leaves enable_HTP_FP16_precision_ at its default true.
  // On Linux x86_64, FP16+no-soc_model throws; provide a soc_model so the
  // constructor can proceed past the FP16 validation. The invalid value is
  // parsed by ParseBoolOption, which logs VERBOSE (not ERROR) in its else-branch.
  ctx.session_config[EPKey("soc_model")] = "60";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
               "Invalid value for ep.qnnexecutionprovider.enable_htp_fp16_precision");
}

// Covers the ctor WARNING that fires when enable_htp_fp16_clamp_overflow=1 but
// the QAIRT SDK in use lacks the backend enum. The test mirrors the source's
// #ifndef QNN_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE guard so it self-disables when a
// future QAIRT uplevel defines the macro (see qnn_def.h for the version gate).
#ifndef QNN_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpFp16ClampOverflowTrueOnUnsupportedSdk_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("enable_htp_fp16_clamp_overflow")] = "1";
  ctx.session_config[EPKey("soc_model")] = "60";  // avoids FP16+no-soc_model throw
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
               "enable_htp_fp16_clamp_overflow was requested but the QNN HTP SDK in use does not support it");
}
#endif  // !QNN_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE

// Covers the ctor WARNING that fires when enable_htp_cross_device_prepare=1 but the
// current build lacks cross-device-prepare support (QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
// requires QNN_ARCH_ARM64, which is never true on this unit-test host). The guard
// mirrors the source's own #ifndef so the test self-disables if a future arm64 unit-test
// tier defines the macro (see qnn_def.h for the version/arch gate).
#ifndef QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableCrossDevicePrepareOnUnsupportedBuild_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("enable_htp_cross_device_prepare")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "HTP cross device prepare is not available in current build.");
}
#endif  // !QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableCrossDevicePrepareDefault_NoWarningLogged_Succeeds) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  // enable_htp_cross_device_prepare defaults to false, so the "not available" warning
  // (which only fires when the option was explicitly requested) must not be logged.
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  for (const auto& rec : ctx.log_records) {
    EXPECT_EQ(rec.message.find("HTP cross device prepare is not available in current build."), std::string::npos)
        << "Unexpected cross-device-prepare log with default (unset) option: " << rec.message;
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMonolithicLstmTrue_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_monolithic_lstm")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMonolithicLstmInvalid_LogsVerbose) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("enable_htp_monolithic_lstm")] = "maybe";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
               "Invalid value for ep.qnnexecutionprovider.enable_htp_monolithic_lstm");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpPredication_ParsesBoolOption) {
  for (const std::string value : {"", "0", "1", "maybe"}) {
    SCOPED_TRACE(value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    if (!value.empty()) {
      ctx.session_config[EPKey("enable_htp_predication")] = value;
    }
    auto factory = MakeFactory(ctx);
    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
#ifndef QNN_HTP_PREDICATION_AVAILABLE
    if (value == "1") {
      ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
                   "enable_htp_predication was requested but the QNN HTP SDK in use does not support it");
    }
#endif
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 "User specified " + EPKey("enable_htp_predication") + ": " + (value == "1" ? "1" : "0"));
    if (value == "maybe") {
      ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                   "Invalid value for ep.qnnexecutionprovider.enable_htp_predication");
    }
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_DisableHtpAdvancedActivationFusion_ParsesBoolOption) {
  for (const std::string value : {"", "0", "1", "maybe"}) {
    SCOPED_TRACE(value.empty() ? "default" : value);
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    const std::string key = EPKey("disable_htp_advanced_activation_fusion");
    if (!value.empty()) {
      ctx.session_config[key] = value;
    }
    auto factory = MakeFactory(ctx);
    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 "User specified " + key + ": " + (value == "1" ? "1" : "0"));
    if (value == "maybe") {
      ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE, "Invalid value for " + key);
    }
  }
}

#if ORT_QNN_HTP_MATMUL_LUT_SUPPORTED
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMatmulLutTrue_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_matmul_lut")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMatmulLutInvalid_LogsVerbose) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("enable_htp_matmul_lut")] = "maybe";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
               "Invalid value for ep.qnnexecutionprovider.enable_htp_matmul_lut");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMatmulLutFalse_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_matmul_lut")] = "0";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}
#else
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMatmulLutUnsupported_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_matmul_lut")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpMatmulLutUnsupportedInvalidValue_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_matmul_lut")] = "maybe";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}
#endif

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EmbedModeInvalidValue_Succeeds) {
  EpStubContext ctx;
  ctx.session_config["ep.context_embed_mode"] = "2";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EmbedModeConflictsWithShareContexts_LogsError) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config["ep.context_embed_mode"] = "1";
  ctx.session_config["ep.share_ep_contexts"] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
               "Weight sharing enabled conflict with EP context embed mode.");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EmbedModeConflictsWithHtpShareResourceOpt_LogsError) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config["ep.context_embed_mode"] = "1";
  ctx.session_config[EPKey("htp_share_resource_optimization")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR,
               "HTP share resource optimization enabled conflict with EP context embed mode.");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_DisableCpuFallbackWithOffloadConflict_LogsInfo) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config["session.disable_cpu_ep_fallback"] = "1";
  // offload_graph_io_quantization defaults to "1" (true), so this covers
  // the conflict-detection branch.
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_INFO, "Fallback to CPU EP is disabled");
}

// InitQnnSerializerConfig: dir set but dump not enabled → warning branch
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_IrDlcDirWithoutDumpEnabled_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("dump_qnn_ir_dlc")] = "0";
  ctx.session_config[EPKey("dump_qnn_ir_dlc_dir")] = "/tmp/qnn_dlc_out";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
               "Provided a directory for dumping QNN graphs to DLC, but did not set dump_qnn_ir_dlc to 1.");
}

// IrBackendPath set but dump not enabled → warning
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_IrBackendPathWithoutDumpEnabled_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("dump_qnn_ir_dlc")] = "0";
  ctx.session_config[EPKey("qnn_ir_backend_path")] = "/tmp/libQnnIr_custom.so";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Provided a path to the Ir backend");
}

// Json QNN graph dump: dir set but dump not enabled → warning
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_JsonGraphDirWithoutDumpEnabled_LogsWarning) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("dump_json_qnn_graph")] = "0";
  ctx.session_config[EPKey("json_qnn_graph_dir")] = "/tmp/qnn_json_graphs";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
               "Provided a directory for dumping QNN JSON graphs, but did not enable dumping of QNN JSON graphs.");
}

// ParseBoolOption: value is neither "0" nor "1" → logs VERBOSE "Invalid value"
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_BoolOptionInvalidValue_LogsVerbose) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  // offload_graph_io_quantization uses ParseBoolOption with default true.
  // "x" is neither 0 nor 1, so the else-branch of ParseBoolOption fires.
  ctx.session_config[EPKey("offload_graph_io_quantization")] = "x";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
               "Invalid value for ep.qnnexecutionprovider.offload_graph_io_quantization");
}

// IR backend path AND dump enabled → "IR  backend path" info log in InitQnnSerializerConfig.
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_IrBackendPathWithDumpEnabled_LogsInfo) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("dump_qnn_ir_dlc")] = "1";
  ctx.session_config[EPKey("qnn_ir_backend_path")] = "/custom/libQnnIr.so";
  ctx.session_config[EPKey("soc_model")] = "60";  // avoids FP16+no-soc_model throw
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_INFO, "IR  backend path: /custom/libQnnIr.so");
}

// EP input graph dump enabled with no dir → falls back to std::filesystem::current_path() in the QnnEp ctor.
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_DumpEpInputGraphNoDir_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("dump_qnn_ep_input_graph")] = "1";
  // No dump_qnn_ep_input_graph_dir → falls back to current_path() in the QnnEp ctor.
  // ProbeDumpDirectoryWritable on cwd should succeed, so no throw.
  ctx.session_config[EPKey("soc_model")] = "60";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_VtcmMbMalformed_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("vtcm_mb")] = "abc";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelMalformed_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("soc_model")] = "xyz";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelStringName_SM8750_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("soc_model")] = "SM8750";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelStringName_Lowercase_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("soc_model")] = "sm8550";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelStringName_UnrecognizedName_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("soc_model")] = "FOOBAR";
  auto factory = MakeFactory(ctx);
  // Unrecognized name falls back to UNKNOWN (0) with a warning — must not throw.
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_SocModelBf16WithStringName_Throws) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_bf16_enable")] = "1";
  ctx.session_config[EPKey("soc_model")] = "SM8550";  // maps to 43, which is < 88
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}

// Non-writable json_qnn_graph_dir exercises ProbeDumpDirectoryWritable's
// failure branch; ctor recovers (disables dump internally) rather than throwing.
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_DumpJsonGraphDirNonWritable_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("dump_json_qnn_graph")] = "1";
  ctx.session_config[EPKey("json_qnn_graph_dir")] = "/proc/nonexistent/x";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphSplittingThreadsWithoutEnable_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_graph_splitting_num_prepare_threads")] = "4";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpNumCores_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_num_cores")] = "2";
  ctx.session_config["ep.context_enable"] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpNumCoresDefault_Succeeds) {
  EpStubContext ctx;
  // htp_num_cores not set - default 0, no NUM_CORES config pushed.
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpNumCoresMalformed_Succeeds) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("htp_num_cores")] = "abc";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR, "Ignoring malformed");
}

TEST_F(QnnUnit_ExecutionProviderTest, HtpContextInitAcceleration_ValidatesOption) {
  {
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("htp_context_init_acceleration")] = "1";
    auto factory = MakeFactory(ctx);
    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 36)
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 "User specified " + EPKey("htp_context_init_acceleration") + ": 1");
#else
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
                 "htp_context_init_acceleration is not supported with QAIRT SDK < 2.47. "
                 "Ignoring the option.");
#endif
  }
  {
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx.session_config[EPKey("htp_context_init_acceleration")] = "invalid";
    auto factory = MakeFactory(ctx);
    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
                 "Invalid value for " + EPKey("htp_context_init_acceleration"));
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpGraphSplitting_Default_Succeeds) {
  // Default (not set) must not log any graph-splitting warnings or errors.
  // VERBOSE is intentionally captured so the severity filter below can verify
  // there are no WARNING/ERROR-level graph-splitting messages; the pre-existing
  // VERBOSE "User specified ... enable_htp_graph_splitting: 0" from ParseBoolOption
  // is expected and excluded by the severity check.
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  for (const auto& rec : ctx.log_records) {
    if (rec.severity >= ORT_LOGGING_LEVEL_WARNING) {
      EXPECT_EQ(rec.message.find("graph_splitting"), std::string::npos)
          << "Unexpected graph-splitting warning: " << rec.message;
    }
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpGraphSplitting_Enabled_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_graph_splitting")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

// Two sessions: one with graph splitting enabled, one without.
// Verifies the enabled flag is independently translated per session via the
// VERBOSE log emitted when enable_htp_graph_splitting=1 is parsed.
// Gated: the VERBOSE log is only compiled in when QNN_HTP_GRAPH_SPLITTING_AVAILABLE
// (SDK >= 2.49); on older builds enable_htp_graph_splitting_ is silently forced
// to false and no VERBOSE log is emitted.
#ifdef QNN_HTP_GRAPH_SPLITTING_AVAILABLE
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_EnableHtpGraphSplitting_TwoSessions_EachTranslatesOwnValue) {
  // Session 1: graph splitting enabled — must log the verbose confirmation.
  {
    EpStubContext ctx1;
    ctx1.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx1.session_config[EPKey("enable_htp_graph_splitting")] = "1";
    auto factory1 = MakeFactory(ctx1);
    EXPECT_NO_THROW({ auto ep1 = MakeEp(*factory1, ctx1); });
    ExpectLogged(ctx1, ORT_LOGGING_LEVEL_VERBOSE, "enable_htp_graph_splitting: 1");
  }

  // Session 2: graph splitting not set — must NOT emit the graph-splitting verbose log.
  {
    EpStubContext ctx2;
    ctx2.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    auto factory2 = MakeFactory(ctx2);
    EXPECT_NO_THROW({ auto ep2 = MakeEp(*factory2, ctx2); });
    for (const auto& rec : ctx2.log_records) {
      EXPECT_EQ(rec.message.find("enable_htp_graph_splitting: 1"), std::string::npos)
          << "Session 2 (splitting disabled) unexpectedly logged: " << rec.message;
    }
  }
}
#endif  // QNN_HTP_GRAPH_SPLITTING_AVAILABLE

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphSplittingNumPrepareThreads_WithEnable_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_graph_splitting")] = "1";
  ctx.session_config[EPKey("htp_graph_splitting_num_prepare_threads")] = "4";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphSplittingNumPrepareThreads_ZeroSingleThreaded_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_graph_splitting")] = "1";
  ctx.session_config[EPKey("htp_graph_splitting_num_prepare_threads")] = "0";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

// Two sessions with different htp_graph_splitting_num_prepare_threads values must
// each translate their own value independently. The VERBOSE log emitted at parse
// time is the observable signal: each EP's log capture must contain exactly its
// own value and not the other session's value.
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphSplittingNumPrepareThreads_TwoSessions_EachTranslatesOwnValue) {
  // Session 1: 4 threads.
  {
    EpStubContext ctx1;
    ctx1.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx1.session_config[EPKey("enable_htp_graph_splitting")] = "1";
    ctx1.session_config[EPKey("htp_graph_splitting_num_prepare_threads")] = "4";
    auto factory1 = MakeFactory(ctx1);
    EXPECT_NO_THROW({ auto ep1 = MakeEp(*factory1, ctx1); });
    ExpectLogged(ctx1, ORT_LOGGING_LEVEL_VERBOSE, "htp_graph_splitting_num_prepare_threads: 4");
    for (const auto& rec : ctx1.log_records) {
      if (rec.message.find("htp_graph_splitting_num_prepare_threads:") != std::string::npos) {
        EXPECT_NE(rec.message.find("4"), std::string::npos)
            << "Session 1 logged wrong thread count: " << rec.message;
        EXPECT_EQ(rec.message.find("8"), std::string::npos)
            << "Session 1 unexpectedly contains session 2's value: " << rec.message;
      }
    }
  }

  // Session 2: 8 threads — entirely independent EP instance with its own config.
  {
    EpStubContext ctx2;
    ctx2.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
    ctx2.session_config[EPKey("enable_htp_graph_splitting")] = "1";
    ctx2.session_config[EPKey("htp_graph_splitting_num_prepare_threads")] = "8";
    auto factory2 = MakeFactory(ctx2);
    EXPECT_NO_THROW({ auto ep2 = MakeEp(*factory2, ctx2); });
    ExpectLogged(ctx2, ORT_LOGGING_LEVEL_VERBOSE, "htp_graph_splitting_num_prepare_threads: 8");
    for (const auto& rec : ctx2.log_records) {
      if (rec.message.find("htp_graph_splitting_num_prepare_threads:") != std::string::npos) {
        EXPECT_NE(rec.message.find("8"), std::string::npos)
            << "Session 2 logged wrong thread count: " << rec.message;
        EXPECT_EQ(rec.message.find("4"), std::string::npos)
            << "Session 2 unexpectedly contains session 1's value: " << rec.message;
      }
    }
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_GraphSplittingNumPrepareThreads_OldSdk_LogsWarning) {
  // QNN_HTP_CONTEXT_CONFIG_OPTION_GRAPH_SPLITTING_NUM_PREPARE_THREADS is available from
  // QNN API 2.39 (QAIRT 2.51+). On those builds the warning path is compiled out, so skip.
#if QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 39)
  GTEST_SKIP() << "QAIRT SDK >= 2.51 (QNN API >= 2.39): num_prepare_threads is supported natively; "
                  "old-SDK warning path is not compiled in.";
#endif
  // When built against SDK < 2.51, setting the option must log a warning and be ignored.
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("enable_htp_graph_splitting")] = "1";
  ctx.session_config[EPKey("htp_graph_splitting_num_prepare_threads")] = "4";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING,
               "htp_graph_splitting_num_prepare_threads was set but this build was compiled against "
               "QAIRT SDK < 2.51");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_UseNativeMatMulEnabled_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("use_native_matmul")] = "1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_UseNativeMatMulInvalidValue_LogsVerbose) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("use_native_matmul")] = "x";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_VERBOSE,
               "Invalid value for ep.qnnexecutionprovider.use_native_matmul");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_ForceSymmetricUint16OnMatMul_ParsesValues) {
  for (const char* value : {static_cast<const char*>(nullptr), "0", "1", "2"}) {
    SCOPED_TRACE(value ? value : "default");
    EpStubContext ctx;
    ctx.log_severity = ORT_LOGGING_LEVEL_WARNING;
    if (value) {
      ctx.session_config[EPKey("force_symmetric_uint16_on_matmul")] = value;
    }
    auto factory = MakeFactory(ctx);
    auto ep = MakeEp(*factory, ctx);
    EXPECT_EQ(GetModelSettingsForTest(*ep).force_symmetric_uint16_on_matmul,
              value && std::string(value) == "1");
    size_t invalid_value_logs = 0;
    for (const auto& record : ctx.log_records) {
      if (record.message.find("Invalid value for ep.qnnexecutionprovider.force_symmetric_uint16_on_matmul") !=
          std::string::npos) {
        ++invalid_value_logs;
        EXPECT_EQ(record.severity, ORT_LOGGING_LEVEL_WARNING);
        EXPECT_NE(record.message.find("(" + std::string(value ? value : "") + ")"), std::string::npos);
        EXPECT_NE(record.message.find("Only 0 or 1 allowed. Using default value 0."), std::string::npos);
      }
    }
    const bool invalid_value = value && std::string(value) != "0" && std::string(value) != "1";
    EXPECT_EQ(invalid_value_logs, invalid_value ? 1u : 0u);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpNumCoresNegative_Succeeds) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("htp_num_cores")] = "-1";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR, "Ignoring malformed");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpNumCoresTrailingCharacters_Succeeds) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("htp_num_cores")] = "2cores";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR, "Ignoring malformed");
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_HtpNumCoresOverflow_Succeeds) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  ctx.session_config[EPKey("htp_num_cores")] = "4294967296";
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_ERROR, "Ignoring malformed");
}

// ===========================================================================
// Group 8: Constructor — early throws
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_PrepareOnlyWithoutContextCache_Throws) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_prepare_only")] = "1";
  // ep.context_enable defaults to "0", so this combination must throw.
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_Bf16EnabledWithoutSocModel_Throws) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_bf16_enable")] = "1";
  // soc_model not set → defaults to QNN_SOC_MODEL_UNKNOWN → must throw.
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_Bf16EnabledWithLowSocModel_Throws) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_bf16_enable")] = "1";
  ctx.session_config[EPKey("soc_model")] = "50";  // < 88, should throw
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_Bf16EnabledWithValidSocModel_Succeeds) {
  EpStubContext ctx;
  ctx.session_config[EPKey("htp_bf16_enable")] = "1";
  ctx.session_config[EPKey("soc_model")] = "88";  // >= 88, ok
  auto factory = MakeFactory(ctx);
  EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
}

#if defined(__linux__) && !defined(__aarch64__)
TEST_F(QnnUnit_ExecutionProviderTest, Ctor_FP16EnabledWithoutSocModel_ThrowsOnLinux) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_fp16_precision")] = "1";
  // soc_model not set → QNN_SOC_MODEL_UNKNOWN → throws on Linux x86_64
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}
#endif

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_MultiSocWithoutContextCache_Throws) {
  EpStubContext ctx;
  // Comma-separated soc_model triggers multi-SoC path.
  ctx.session_config[EPKey("soc_model")] = "60,73";
  ctx.session_config[EPKey("htp_arch")] = "73,75";
  // context_cache_enabled defaults to "0" → must throw.
  auto factory = MakeFactory(ctx);
  EXPECT_THROW({ auto ep = MakeEp(*factory, ctx); }, std::runtime_error);
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_MultiSocWithShareEpContexts_Succeeds) {
#if QNN_ARCH_ARM64 && !defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
  GTEST_SKIP() << "Multi-SoC context generation requires cross-device prepare on ARM64.";
#endif
  // Both intermediate and final weight-sharing sessions accept multi-SoC options.
  for (const char* stop_share_ep_contexts : {"0", "1"}) {
    SCOPED_TRACE(stop_share_ep_contexts);
    EpStubContext ctx;
    ctx.session_config[EPKey("soc_model")] = "60,73";
    ctx.session_config[EPKey("htp_arch")] = "73,75";
    ctx.session_config["ep.context_enable"] = "1";
    ctx.session_config["ep.context_embed_mode"] = "0";
    ctx.session_config["ep.share_ep_contexts"] = "1";
    ctx.session_config["ep.stop_share_ep_contexts"] = stop_share_ep_contexts;
#ifdef QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
    ctx.session_config[EPKey("enable_htp_cross_device_prepare")] = "1";
#endif
    auto factory = MakeFactory(ctx);
    EXPECT_NO_THROW({ auto ep = MakeEp(*factory, ctx); });
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, Ctor_MultiSocHtpConfigs_PreservesCommonFieldsAndPerSocVtcm) {
#if QNN_ARCH_ARM64 && !defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
  GTEST_SKIP() << "Multi-SoC context generation requires cross-device prepare on ARM64.";
#endif
  EpStubContext ctx;
  ctx.session_config[EPKey("soc_model")] = "60,73";
  ctx.session_config[EPKey("htp_arch")] = "73,75";
  ctx.session_config["ep.context_enable"] = "1";
  ctx.session_config[EPKey("vtcm_mb")] = "4,8";
  ctx.session_config[EPKey("htp_graph_finalization_optimization_mode")] = "1";
  ctx.session_config[EPKey("enable_htp_fp16_precision")] = "1";
  ctx.session_config[EPKey("enable_htp_monolithic_lstm")] = "1";
  ctx.session_config[EPKey("enable_htp_fp16_clamp_overflow")] = "1";
  ctx.session_config[EPKey("enable_htp_matmul_lut")] = "0";
  ctx.session_config[EPKey("htp_num_cores")] = "3";
  ctx.session_config[EPKey("enable_htp_predication")] = "1";
  ctx.session_config[EPKey("disable_htp_advanced_activation_fusion")] = "1";
#ifdef QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
  ctx.session_config[EPKey("enable_htp_cross_device_prepare")] = "1";
#endif
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);

  // Inspect ParsePerSocHtpConfigs output rather than reproducing its initialization.
  const auto& configs = GetPerSocHtpGraphConfigsForTest(*ep);
  constexpr std::array<int32_t, 2> expected_vtcm = {4, 8};
  ASSERT_EQ(configs.size(), expected_vtcm.size());
  for (size_t i = 0; i < configs.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(configs[i].vtcm_size_in_mb, expected_vtcm[i]);
    EXPECT_EQ(configs[i].htp_graph_finalization_opt_mode, qnn::HtpGraphFinalizationOptimizationMode::kMode1);
    EXPECT_TRUE(configs[i].enable_htp_fp16_precision);
    EXPECT_TRUE(configs[i].enable_htp_monolithic_lstm);
    EXPECT_TRUE(configs[i].enable_htp_fp16_clamp_overflow);
    EXPECT_FALSE(configs[i].enable_htp_matmul_lut);
    EXPECT_EQ(configs[i].htp_num_cores, 3u);
    EXPECT_TRUE(configs[i].disable_htp_advanced_activation_fusion);
#ifdef QNN_HTP_PREDICATION_AVAILABLE
    EXPECT_TRUE(configs[i].enable_htp_predication);
#else
    EXPECT_FALSE(configs[i].enable_htp_predication);
#endif
  }
}

// ===========================================================================
// Group 9: GetCompiledModelCompatibilityInfoImpl
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, GetCompiledModelCompatibilityInfo_DefaultInfo_ReturnsEmpty) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  // compatibility_info_ is default-initialised (all-zero versions) → returns ""
  const char* info = ep_ptr->GetCompiledModelCompatibilityInfo(ep_ptr, nullptr);
  EXPECT_STREQ(info, "");
}

// ===========================================================================
// Group 10: ValidateCompiledModelCompatibilityInfo
//
// On x86_64 (the only host QNN_EP_INTERNAL_SYMBOL_ACCESS covers today), the
// function returns EP_NOT_APPLICABLE at the empty-input branch or the
// #if !defined(__aarch64__)... x86-skip guard before any field parsing runs.
// The two tests below cover both reachable branches; parser branches are
// left for a future arm64 UT tier.
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, ValidateCompatibilityInfo_EmptyString_LogsNoInfoAndReturnsNotApplicable) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);

  OrtCompiledModelCompatibility compat = OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL;
  OrtStatus* s;
  {
    UseGlobalEpStubs use(ctx);
    s = ep->ValidateCompiledModelCompatibilityInfo(nullptr, 0, "", &compat);
  }
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(compat, OrtCompiledModelCompatibility_EP_NOT_APPLICABLE);
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "No compatibility info to be validated.");
}

TEST_F(QnnUnit_ExecutionProviderTest, ValidateCompatibilityInfo_NonEmptyOnX86Host_LogsSkipAndReturnsNotApplicable) {
#if QNN_ARCH_ARM64
  GTEST_SKIP() << "Compatibility validation is only skipped on x86 hosts.";
#endif
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);

  // Any non-empty info string trips the x86 platform-skip guard on this test
  // host (see Group 10 header). Input shape is irrelevant — pick a 6-field
  // string that would be well-formed on aarch64 to make that clear.
  OrtCompiledModelCompatibility compat = OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL;
  OrtStatus* s;
  {
    UseGlobalEpStubs use(ctx);
    s = ep->ValidateCompiledModelCompatibilityInfo(
        nullptr, 0, "1:1.0.0:2.1.0:3.0.0:73:0", &compat);
  }
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(compat, OrtCompiledModelCompatibility_EP_NOT_APPLICABLE);
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Skip compatibility validation on x86 platforms.");
}

TEST_F(QnnUnit_ExecutionProviderTest,
       ValidateCompatibilityInfo_MalformedOnArm64_LogsDeserializationFailureAndReturnsNotApplicable) {
#if !QNN_ARCH_ARM64
  GTEST_SKIP() << "Compatibility-info parsing is only reached on ARM64 hosts.";
#endif
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_VERBOSE;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);

  OrtCompiledModelCompatibility compat = OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL;
  OrtStatus* s;
  {
    UseGlobalEpStubs use(ctx);
    s = ep->ValidateCompiledModelCompatibilityInfo(nullptr, 0, "not:valid:compatibility:info", &compat);
  }
  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(compat, OrtCompiledModelCompatibility_EP_NOT_APPLICABLE);
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Skip compatibility validation due to deserialization failure:");
}

// ===========================================================================
// Group 11: SetDynamicOptionsImpl
// ===========================================================================

TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_PrepareOnly_EarlyReturn) {
  EpStubContext ctx;
  ctx.session_config[EPKey("enable_htp_prepare_only")] = "1";
  ctx.session_config["ep.context_enable"] = "1";  // also set so ctor doesn't throw
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  const char* keys[] = {"ep.dynamic.workload_type"};
  const char* vals[] = {"Default"};
  OrtStatus* s = ep_ptr->SetDynamicOptions(ep_ptr, keys, vals, 1);
  // prepare_only_ is true → early return nullptr with a warning log.
  EXPECT_EQ(s, nullptr);
}

TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_UnsupportedKey_ReturnsError) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  const char* keys[] = {"ep.dynamic.nonexistent_option"};
  const char* vals[] = {"anything"};
  OrtStatus* s = ep_ptr->SetDynamicOptions(ep_ptr, keys, vals, 1);
  ASSERT_NE(s, nullptr);
  const auto* rec = reinterpret_cast<const StatusRecord*>(s);
  EXPECT_EQ(rec->code, ORT_INVALID_ARGUMENT);
  ctx.stub_ort_api.ReleaseStatus(s);
}

TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_KvcacheNoGenieManager_ReturnsError) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  const char* keys[] = {"kvcache_rewind"};
  const char* vals[] = {"1024"};
  OrtStatus* s = ep_ptr->SetDynamicOptions(ep_ptr, keys, vals, 1);
  // genie_backend_manager_ is null → returns ORT_INVALID_ARGUMENT
  ASSERT_NE(s, nullptr);
  const auto* rec = reinterpret_cast<const StatusRecord*>(s);
  EXPECT_EQ(rec->code, ORT_INVALID_ARGUMENT);
  ctx.stub_ort_api.ReleaseStatus(s);
}

TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_KvcacheRejectsMalformedValues) {
  constexpr std::array<const char*, 6> invalid_values = {
      "abc", "12abc", " 10", "+10", "-1", "18446744073709551616"};

  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());
  const char* keys[] = {"kvcache_rewind"};

  for (const char* invalid_value : invalid_values) {
    SCOPED_TRACE(invalid_value);
    const char* values[] = {invalid_value};
    OrtStatus* status = ep_ptr->SetDynamicOptions(ep_ptr, keys, values, 1);

    ASSERT_NE(status, nullptr);
    const auto* record = reinterpret_cast<const StatusRecord*>(status);
    EXPECT_EQ(record->code, ORT_INVALID_ARGUMENT);
    EXPECT_EQ(record->msg, "Invalid kvcache_rewind value.");
    ctx.stub_ort_api.ReleaseStatus(status);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_HtpPerfModeOnCpuBackend_NoOp) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  // Backend type defaults to CPU (no SetupBackend called), so this key
  // triggers the "not HTP/DSP" early-return branch.
  const char* keys[] = {"ep.dynamic.qnn_htp_performance_mode"};
  const char* vals[] = {"burst"};
  OrtStatus* s = ep_ptr->SetDynamicOptions(ep_ptr, keys, vals, 1);
  EXPECT_EQ(s, nullptr);
}

// Negative: an inapplicable HTP option must not mask an invalid option, in either key order.
TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_HtpPerfModeOnCpuBackend_DoesNotMaskInvalidOption) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  const char* htp_first_keys[] = {"ep.dynamic.qnn_htp_performance_mode", "ep.dynamic.workload_type"};
  const char* htp_first_vals[] = {"burst", "invalid"};
  const char* htp_last_keys[] = {"ep.dynamic.workload_type", "ep.dynamic.qnn_htp_performance_mode"};
  const char* htp_last_vals[] = {"invalid", "burst"};

  for (int order = 0; order < 2; ++order) {
    SCOPED_TRACE(order == 0 ? "HTP option first" : "HTP option last");
    OrtStatus* s = order == 0 ? ep_ptr->SetDynamicOptions(ep_ptr, htp_first_keys, htp_first_vals, 2)
                              : ep_ptr->SetDynamicOptions(ep_ptr, htp_last_keys, htp_last_vals, 2);
    ASSERT_NE(s, nullptr);
    const auto* rec = reinterpret_cast<const StatusRecord*>(s);
    EXPECT_EQ(rec->code, ORT_INVALID_ARGUMENT);
    EXPECT_EQ(rec->msg, "Invalid EP Workload Type.");
    ctx.stub_ort_api.ReleaseStatus(s);
  }
}

// Positive: an inapplicable HTP option is ignored and a valid option after it still succeeds.
TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_HtpPerfModeOnCpuBackend_FollowedByValidOption_Succeeds) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  const char* keys[] = {"ep.dynamic.qnn_htp_performance_mode", "ep.dynamic.workload_type"};
  const char* vals[] = {"burst", "Default"};
  OrtStatus* s = ep_ptr->SetDynamicOptions(ep_ptr, keys, vals, 2);
  EXPECT_EQ(s, nullptr);
}

TEST_F(QnnUnit_ExecutionProviderTest, SetDynamicOptions_EmptyOptionList_Succeeds) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());

  OrtStatus* s = ep_ptr->SetDynamicOptions(ep_ptr, nullptr, nullptr, 0);
  EXPECT_EQ(s, nullptr);
}

// ===========================================================================
// Group 12: GetHardwareDeviceIncompatibilityDetails
// ===========================================================================

// With a non-existent backend path, LoadBackend fails → "Unable to load backend"
// error message → classified as MISSING_DEPENDENCY.
// SetupBackend is called with the real ORT API (no global override after MakeEp).
TEST_F(QnnUnit_ExecutionProviderTest, GetHardwareDeviceIncompatibilityDetails_NonExistentBackend_ReturnsMissingDependency) {
  EpStubContext ctx;
  ctx.session_config[EPKey("backend_path")] = "/nonexistent/libQnnFake.so";
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);

  // Activate current_ so the SetDetails stub can capture the classification.
  // No OrtGlobalApiOverride: SetupBackend must run under the real ORT API.
  UseEpStubs use_stubs(ctx);
  auto* fake_hw = reinterpret_cast<const OrtHardwareDevice*>(kFakeToken);
  auto* fake_details = reinterpret_cast<OrtDeviceEpIncompatibilityDetails*>(kFakeToken);
  OrtStatus* s = ep->GetHardwareDeviceIncompatibilityDetails(fake_hw, fake_details);

  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(ctx.last_incompatibility_reason, OrtDeviceEpIncompatibility_MISSING_DEPENDENCY);
}

// ===========================================================================
// Group 13: Real-HTP-backend paths (QnnUnit_ExecutionProviderHtpTest)
//
// These tests construct QnnEp directly and invoke methods that internally call
// qnn_backend_manager_->SetupBackend(), which loads a real platform HTP backend. They
// never create an ORT session, so they are unit-tier component tests (mirroring
// QnnUnit_BackendManagerHtpTest) and GTEST_SKIP() when the backend is absent.
// ===========================================================================

class QnnUnit_ExecutionProviderHtpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    SharedContext::GetInstance().ResetSharedQnnBackendManager();

    // Skip when the platform HTP backend is unavailable (non-SDK environment).
    QnnRealHtpBackendContext htp_check;
    if (!htp_check.IsValid()) {
      GTEST_SKIP() << QnnHtpBackendLibraryName() << " not available";
    }

    ctx_.session_config[EPKey("backend_path")] = QnnHtpBackendLibraryName();
    factory_ = MakeFactory(ctx_);
    ep_ = MakeEp(*factory_, ctx_);
  }

  void TearDown() override {
    ep_.reset();
    factory_.reset();
    SharedContext::GetInstance().ResetSharedQnnBackendManager();
  }

  EpStubContext ctx_;
  std::unique_ptr<QnnEpFactory> factory_;
  std::unique_ptr<QnnEp> ep_;
};

// Covers the ValidateCompiledModelCompatibilityInfo backend-not-yet-set-up path:
// is_backend_setup == false → SetupBackend → ValidateCompatibilityInfo → ReleaseResources.
// Compatibility string format: backend_id:sdk_ver:api_ver:blob_ver:htp_arch:is_usr_drv.
TEST_F(QnnUnit_ExecutionProviderHtpTest, ValidateCompatibilityInfo_BackendNotSetup_CallsSetupBackend) {
  const char* info = "1:2.0.0:1.22.0:3.0.0:73:0";
  OrtCompiledModelCompatibility compat = OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL;

  OrtStatus* s = ep_->ValidateCompiledModelCompatibilityInfo(nullptr, 0, info, &compat);

  // Status may be null (success) or non-null (version mismatch with the loaded
  // backend); either way the SetupBackend branch is covered. Ensure no crash and
  // release any status.
  if (s) {
    Ort::GetApi().ReleaseStatus(s);
  }
  SUCCEED();
}

// Covers the GetHardwareDeviceIncompatibilityDetails success path:
// SetupBackend succeeds with the platform HTP backend → SetDetails(NONE, QNN_SUCCESS, nullptr).
TEST_F(QnnUnit_ExecutionProviderHtpTest, GetHardwareDeviceIncompatibilityDetails_HtpBackend_ReturnsNone) {
  // Activate current_ so the SetDetails stub captures the classification.
  // No OrtGlobalApiOverride: SetupBackend must run under the real ORT API.
  UseEpStubs use_stubs(ctx_);
  auto* fake_hw = reinterpret_cast<const OrtHardwareDevice*>(kFakeToken);
  auto* fake_details = reinterpret_cast<OrtDeviceEpIncompatibilityDetails*>(kFakeToken);
  OrtStatus* s = ep_->GetHardwareDeviceIncompatibilityDetails(fake_hw, fake_details);

  EXPECT_EQ(s, nullptr);
  EXPECT_EQ(ctx_.last_incompatibility_reason, OrtDeviceEpIncompatibility_NONE);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

// PopulateHtpGraphConfigs tests - no QNN hardware or EP internals needed.
#if !defined(ORT_MINIMAL_BUILD)

#include <gtest/gtest.h>
#include "core/providers/qnn/builder/qnn_htp_graph_configs.h"

namespace onnxruntime {
namespace test {

static const QnnHtpGraph_CustomConfig_t* FindHtpGraphOption(
    qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t>& builder,
    QnnHtpGraph_ConfigOption_t target_option) {
  const QnnGraph_Config_t** cfgs = builder.GetQnnConfigs();
  if (!cfgs) return nullptr;
  for (; *cfgs; ++cfgs) {
    if ((*cfgs)->option == QNN_GRAPH_CONFIG_OPTION_CUSTOM) {
      auto* htp = static_cast<const QnnHtpGraph_CustomConfig_t*>((*cfgs)->customConfig);
      if (htp && htp->option == target_option) {
        return htp;
      }
    }
  }
  return nullptr;
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, NumCores_Pushed) {
  qnn::HtpGraphConfigs_t configs{};
  configs.htp_num_cores = 2;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* found = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_NUM_CORES);
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->numCores, 2u);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, NumCoresZero_NotPushed) {
  qnn::HtpGraphConfigs_t configs{};
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* found = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_NUM_CORES);
  EXPECT_EQ(found, nullptr);
}

#ifdef QNN_HTP_PREDICATION_AVAILABLE
TEST(QnnUnit_PopulateHtpGraphConfigsTest, PredicationEnabled_Pushed) {
  qnn::HtpGraphConfigs_t configs{};
  configs.enable_htp_predication = true;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* found = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_ENABLE_PREDICATION);
  ASSERT_NE(found, nullptr);
  EXPECT_TRUE(found->enablePredication);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, PredicationDefault_NotPushed) {
  qnn::HtpGraphConfigs_t configs{};
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  EXPECT_EQ(FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_ENABLE_PREDICATION), nullptr);
}

#else
TEST(QnnUnit_PopulateHtpGraphConfigsTest, PredicationUnavailable_NotPushed) {
  qnn::HtpGraphConfigs_t configs{};
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> baseline(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, baseline);

  configs.enable_htp_predication = true;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> enabled(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, enabled);
  EXPECT_EQ(enabled.GetSize(), baseline.GetSize());
}
#endif

TEST(QnnUnit_PopulateHtpGraphConfigsTest, NonHtpBackend_SkipsAll) {
  qnn::HtpGraphConfigs_t configs{};
  configs.htp_num_cores = 4;
  configs.vtcm_size_in_mb = 8;
  configs.enable_htp_fp16_precision = true;
  configs.enable_htp_predication = true;
  configs.disable_htp_advanced_activation_fusion = true;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::CPU, configs, builder);

  EXPECT_EQ(builder.GetSize(), 0u);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, AdvancedActivationFusionDisabled_Pushed) {
  qnn::HtpGraphConfigs_t configs{};
  configs.disable_htp_advanced_activation_fusion = true;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* found = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_ADVANCED_ACTIVATION_FUSION);
  ASSERT_NE(found, nullptr);
  EXPECT_FALSE(found->advancedActivationFusion);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, AdvancedActivationFusionDefault_NotPushed) {
  qnn::HtpGraphConfigs_t configs{};
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  EXPECT_EQ(FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_ADVANCED_ACTIVATION_FUSION), nullptr);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, VtcmSize_Pushed) {
  qnn::HtpGraphConfigs_t configs{};
  configs.vtcm_size_in_mb = 8;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* found = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE);
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->vtcmSizeInMB, 8u);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, Fp16Precision_Pushed) {
  qnn::HtpGraphConfigs_t configs{};
  configs.enable_htp_fp16_precision = true;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* found = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION);
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->precision, QNN_PRECISION_FLOAT16);
}

TEST(QnnUnit_PopulateHtpGraphConfigsTest, MultipleConfigs_AllPushed) {
  qnn::HtpGraphConfigs_t configs{};
  configs.htp_num_cores = 3;
  configs.vtcm_size_in_mb = 4;
  configs.enable_htp_fp16_precision = true;
  configs.enable_htp_monolithic_lstm = true;
  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  EXPECT_NE(FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_NUM_CORES), nullptr);
  EXPECT_NE(FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE), nullptr);
  EXPECT_NE(FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION), nullptr);
  EXPECT_NE(FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_MONOLITHIC_LSTM), nullptr);
  EXPECT_GE(builder.GetSize(), 4u);
}

// Check aggregate initialization and a size bound, not the exact field count.
TEST(QnnUnit_PopulateHtpGraphConfigsTest, StructLayout_SizeGuard) {
  qnn::HtpGraphConfigs_t full_init{0,
                                   qnn::HtpGraphFinalizationOptimizationMode::kDefault,
                                   false, false, false, false,
                                   0u, false};
  (void)full_init;
  static_assert(sizeof(qnn::HtpGraphConfigs_t) <= 20,
                "HtpGraphConfigs_t exceeded size bound - review aggregate init sites and this test");
}

// All fields set, verify correct values in QNN config array.
TEST(QnnUnit_PopulateHtpGraphConfigsTest, FullRoundTrip_AllValues) {
  qnn::HtpGraphConfigs_t configs{};
  configs.vtcm_size_in_mb = 16;
  configs.htp_graph_finalization_opt_mode = qnn::HtpGraphFinalizationOptimizationMode::kMode3;
  configs.enable_htp_fp16_precision = true;
  configs.enable_htp_monolithic_lstm = true;
  configs.htp_num_cores = 4;

  qnn::QnnConfigsBuilder<QnnGraph_Config_t, QnnHtpGraph_CustomConfig_t> builder(
      QNN_GRAPH_CONFIG_INIT, QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT);
  qnn::PopulateHtpGraphConfigs(qnn::QnnBackendType::HTP, configs, builder);

  auto* num_cores = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_NUM_CORES);
  ASSERT_NE(num_cores, nullptr);
  EXPECT_EQ(num_cores->numCores, 4u);

  auto* vtcm = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE);
  ASSERT_NE(vtcm, nullptr);
  EXPECT_EQ(vtcm->vtcmSizeInMB, 16u);

  auto* opt = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION);
  ASSERT_NE(opt, nullptr);
  EXPECT_EQ(opt->optimizationOption.floatValue,
            static_cast<float>(qnn::HtpGraphFinalizationOptimizationMode::kMode3));

  auto* precision = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION);
  ASSERT_NE(precision, nullptr);
  EXPECT_EQ(precision->precision, QNN_PRECISION_FLOAT16);

  auto* lstm = FindHtpGraphOption(builder, QNN_HTP_GRAPH_CONFIG_OPTION_MONOLITHIC_LSTM);
  ASSERT_NE(lstm, nullptr);
  EXPECT_EQ(lstm->monolithicLstm, true);
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {

struct SharedLoadManagerTag {
  using type = std::shared_ptr<qnn::QnnBackendManager> QnnEp::*;
  friend type GetQnnEpPrivateMember(SharedLoadManagerTag);
};
template struct QnnEpPrivateMember<SharedLoadManagerTag, &QnnEp::qnn_backend_manager_>;

template <typename Tag, typename Tag::type Member>
struct SharedLoadBackendMember {
  friend typename Tag::type GetSharedLoadBackendMember(Tag) { return Member; }
};
struct SharedLoadSetupTag {
  using type = bool qnn::QnnBackendManager::*;
  friend type GetSharedLoadBackendMember(SharedLoadSetupTag);
};
template struct SharedLoadBackendMember<SharedLoadSetupTag, &qnn::QnnBackendManager::backend_setup_completed_>;
struct SharedLoadInterfaceTag {
  using type = QNN_INTERFACE_VER_TYPE qnn::QnnBackendManager::*;
  friend type GetSharedLoadBackendMember(SharedLoadInterfaceTag);
};
template struct SharedLoadBackendMember<SharedLoadInterfaceTag, &qnn::QnnBackendManager::qnn_interface_>;
struct SharedLoadSystemTag {
  using type = QNN_SYSTEM_INTERFACE_VER_TYPE qnn::QnnBackendManager::*;
  friend type GetSharedLoadBackendMember(SharedLoadSystemTag);
};
template struct SharedLoadBackendMember<SharedLoadSystemTag, &qnn::QnnBackendManager::qnn_sys_interface_>;
struct SharedLoadBackendTag {
  using type = Qnn_BackendHandle_t qnn::QnnBackendManager::*;
  friend type GetSharedLoadBackendMember(SharedLoadBackendTag);
};
template struct SharedLoadBackendMember<SharedLoadBackendTag, &qnn::QnnBackendManager::backend_handle_>;
struct SharedLoadTypeTag {
  using type = qnn::QnnBackendType qnn::QnnBackendManager::*;
  friend type GetSharedLoadBackendMember(SharedLoadTypeTag);
};
template struct SharedLoadBackendMember<SharedLoadTypeTag, &qnn::QnnBackendManager::qnn_backend_type_>;

// Runs the production GetCapability and Compile entry points with native QNN
// callbacks, including graph deserialization and tensor binding. No hardware is needed.
class SharedContextLoadTest : public QnnUnit_ExecutionProviderTest {
 protected:
  ScopedProviderModuleOrtApiOverride provider_api_override_{&Ort::GetApi()};
  EpStubContext ctx_;
  std::unique_ptr<QnnEpFactory> factory_;
  std::filesystem::path directory_;
  FakeValueInfo input_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1}};
  FakeValueInfo output_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1}};
  qnn::QnnTensorWrapper qnn_input_{"x", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32,
                                   qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1}};
  qnn::QnnTensorWrapper qnn_output_{"y", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
                                    qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1}};
  Qnn_Tensor_t input_tensor_{};
  Qnn_Tensor_t output_tensor_{};
  std::array<QnnSystemContext_GraphInfo_t, 3> graphs_{};
  QnnSystemContext_BinaryInfo_t binary_info_{};
  size_t loads_ = 0;
  size_t frees_ = 0;
  static SharedContextLoadTest* current_load_;

  void SetUp() override {
    QnnUnit_ExecutionProviderTest::SetUp();
    current_load_ = this;
    InstallFakeGraphApiStubs(ctx_.stub_ort_api);
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** path) noexcept -> OrtStatus* {
      *path = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ep_api.EpGraphSupportInfo_AddNodesToFuse =
        [](OrtEpGraphSupportInfo*, const OrtNode* const*, size_t, const OrtNodeFusionOptions*) noexcept -> OrtStatus* {
      return nullptr;
    };
    directory_ = std::filesystem::temp_directory_path() /
                 ("qnn_shared_context_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory_);
    std::ofstream(directory_ / "shared.bin", std::ios::binary).put('1');
    ctx_.session_config["ep.share_ep_contexts"] = "1";
    ctx_.session_config["ep.context_enable"] = "0";
    ctx_.session_config["ep.context_embed_mode"] = "0";
    ctx_.session_config["ep.context_file_path"] = (directory_ / "model_ctx.onnx").string();
    ctx_.session_config[EPKey("disable_file_mapped_weights")] = "1";
    ctx_.session_config[EPKey("htp_share_resource_optimization")] = "0";
    factory_ = MakeFactory(ctx_);
    input_tensor_ = qnn_input_.GetQnnTensor();
    output_tensor_ = qnn_output_.GetQnnTensor();
    const std::array<const char*, 3> names{"a", "b", "c"};
    for (size_t i = 0; i < graphs_.size(); ++i) {
      graphs_[i].version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
      auto& info = graphs_[i].graphInfoV1;
      info.graphName = const_cast<char*>(names[i]);
      info.numGraphInputs = 1;
      info.graphInputs = &input_tensor_;
      info.numGraphOutputs = 1;
      info.graphOutputs = &output_tensor_;
    }
    binary_info_.version = QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1;
    binary_info_.contextBinaryInfoV1.numGraphs = static_cast<uint32_t>(graphs_.size());
    binary_info_.contextBinaryInfoV1.graphs = graphs_.data();
    binary_info_.contextBinaryInfoV1.contextBlobVersion = {3, 0, 0};
  }

  void TearDown() override {
    // Factory teardown releases parked graphs before the API tables and logger.
    factory_.reset();
    current_load_ = nullptr;
    std::error_code ec;
    std::filesystem::remove_all(directory_, ec);
    QnnUnit_ExecutionProviderTest::TearDown();
  }

  static std::shared_ptr<qnn::QnnBackendManager> Manager(QnnEp& ep) {
    return ep.*GetQnnEpPrivateMember(SharedLoadManagerTag{});
  }

  std::unique_ptr<QnnEp> NewEp() {
    auto ep = MakeEp(*factory_, ctx_);
    auto manager = Manager(*ep);
    manager.get()->*GetSharedLoadBackendMember(SharedLoadSetupTag{}) = true;
    manager.get()->*GetSharedLoadBackendMember(SharedLoadTypeTag{}) = qnn::QnnBackendType::GPU;
    manager.get()->*GetSharedLoadBackendMember(SharedLoadBackendTag{}) = this;
    auto& api = manager.get()->*GetSharedLoadBackendMember(SharedLoadInterfaceTag{});
    api.contextCreateFromBinary = [](Qnn_BackendHandle_t backend, Qnn_DeviceHandle_t,
                                     const QnnContext_Config_t**, const void*, Qnn_ContextBinarySize_t,
                                     Qnn_ContextHandle_t* context, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t {
      auto& test = *static_cast<SharedContextLoadTest*>(backend);
      ++test.loads_;
      *context = new SharedContextLoadTest*(&test);
      return QNN_SUCCESS;
    };
    api.contextFree = [](Qnn_ContextHandle_t context, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t {
      auto* owner = static_cast<SharedContextLoadTest**>(context);
      ++(*owner)->frees_;
      delete owner;
      return QNN_SUCCESS;
    };
    api.graphRetrieve = [](Qnn_ContextHandle_t context, const char*, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
      *graph = context;
      return QNN_SUCCESS;
    };
    auto& system = manager.get()->*GetSharedLoadBackendMember(SharedLoadSystemTag{});
    system.systemContextCreate = [](QnnSystemContext_Handle_t* context) -> Qnn_ErrorHandle_t {
      *context = current_load_;
      return QNN_SUCCESS;
    };
    system.systemContextGetBinaryInfo = [](QnnSystemContext_Handle_t context, void*, uint64_t,
                                           const QnnSystemContext_BinaryInfo_t** info,
                                           Qnn_ContextBinarySize_t* size) -> Qnn_ErrorHandle_t {
      *info = &static_cast<SharedContextLoadTest*>(context)->binary_info_;
      *size = sizeof(QnnSystemContext_BinaryInfo_t);
      return QNN_SUCCESS;
    };
    system.systemContextFree = [](QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
    return ep;
  }

  struct ContextGraph {
    FakeOpAttr source = FakeOpAttr::MakeString("source", "QNN");
    FakeOpAttr embed = FakeOpAttr::MakeInt64("embed_mode", 0);
    FakeOpAttr main = FakeOpAttr::MakeInt64("main_context", 1);
    FakeOpAttr binary = FakeOpAttr::MakeString("ep_cache_context", "shared.bin");
    FakeGraph graph;
    FakeNode fused;
    ContextGraph(const std::string& name, FakeValueInfo& input, FakeValueInfo& output)
        : graph{{FakeNode{name, "EPContext", "com.microsoft", 1, {&input}, {&output}, {{"source", &source}, {"embed_mode", &embed}, {"main_context", &main}, {"ep_cache_context", &binary}}}},
                {&input},
                {&output},
                {}},
          fused{"fused_" + name, "EPContext", "com.microsoft", 1, {&input}, {&output}} {}
    ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ContextGraph);
  };

  void Capability(QnnEp& ep, ContextGraph& graph) {
    // MakeFactory/MakeEp have their own nested overrides of the TLS stubs.
    UseGlobalEpStubs use(ctx_);
    auto* status = ep.GetCapability(&ep, graph.graph.AsGraph(), reinterpret_cast<OrtEpGraphSupportInfo*>(kFakeToken));
    ASSERT_EQ(status, nullptr) << (status ? ctx_.stub_ort_api.GetErrorMessage(status) : "");
  }

  OrtStatus* Compile(QnnEp& ep, ContextGraph& graph) {
    UseGlobalEpStubs use(ctx_);
    const OrtGraph* raw_graph = graph.graph.AsGraph();
    const OrtNode* node = graph.fused.AsNode();
    OrtNodeComputeInfo* info = nullptr;
    OrtNode* context_node = nullptr;
    auto* status = ep.Compile(&ep, &raw_graph, &node, 1, &info, &context_node);
    if (info) ep.ReleaseNodeComputeInfos(&ep, &info, 1);
    return status;
  }
};
SharedContextLoadTest* SharedContextLoadTest::current_load_ = nullptr;

TEST_F(SharedContextLoadTest, LiveSessionsUseOneNativeContextLoad) {
  ContextGraph a("a", input_, output_), b("b", input_, output_);
  auto ep_a = NewEp();
  Capability(*ep_a, a);
  ASSERT_EQ(Compile(*ep_a, a), nullptr);
  auto ep_b = NewEp();
  EXPECT_NE(Manager(*ep_a), Manager(*ep_b));
  Capability(*ep_b, b);
  EXPECT_EQ(Manager(*ep_a), Manager(*ep_b));
  ASSERT_EQ(Compile(*ep_b, b), nullptr);
  EXPECT_EQ(loads_, 1u);
  EXPECT_EQ(frees_, 0u);
}

TEST_F(SharedContextLoadTest, ProducerCanEndBeforeNextConsumer) {
  ContextGraph a("a", input_, output_), b("b", input_, output_);
  auto ep_a = NewEp();
  Capability(*ep_a, a);
  ASSERT_EQ(Compile(*ep_a, a), nullptr);
  std::weak_ptr<qnn::QnnBackendManager> manager = Manager(*ep_a);
  ep_a.reset();
  EXPECT_FALSE(manager.expired());
  FakeValueInfo dynamic_input{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1}};
  ContextGraph invalid_b("b", dynamic_input, output_);
  auto rejected = NewEp();
  Capability(*rejected, invalid_b);
  auto* status = Compile(*rejected, invalid_b);
  ASSERT_NE(status, nullptr);
  ctx_.stub_ort_api.ReleaseStatus(status);
  rejected.reset();
#ifdef _WIN32
  b.binary.string_value = "tmp/../shared.bin";
#endif
  auto ep_b = NewEp();
  Capability(*ep_b, b);
  EXPECT_EQ(Manager(*ep_b), manager.lock());
  ASSERT_EQ(Compile(*ep_b, b), nullptr);
  EXPECT_EQ(loads_, 1u);
  EXPECT_EQ(frees_, 0u);
}

TEST_F(SharedContextLoadTest, DifferentBinariesWithSameNamesDoNotMatch) {
  ContextGraph a("a", input_, output_), b("b", input_, output_);
  auto ep_a = NewEp();
  Capability(*ep_a, a);
  ASSERT_EQ(Compile(*ep_a, a), nullptr);
  std::ofstream(directory_ / "other.bin", std::ios::binary).put('2');
  b.binary.string_value = "other.bin";
  auto ep_b = NewEp();
  Capability(*ep_b, b);
  ASSERT_EQ(Compile(*ep_b, b), nullptr);
  EXPECT_NE(Manager(*ep_a), Manager(*ep_b));
  EXPECT_EQ(loads_, 2u);
}

TEST_F(SharedContextLoadTest, IncompatibleManagerSettingsDoNotMatch) {
  ContextGraph a("a", input_, output_), b("b", input_, output_);
  auto ep_a = NewEp();
  Capability(*ep_a, a);
  ASSERT_EQ(Compile(*ep_a, a), nullptr);
  ctx_.session_config[EPKey("device_id")] = "1";
  auto ep_b = NewEp();
  Capability(*ep_b, b);
  ASSERT_EQ(Compile(*ep_b, b), nullptr);
  EXPECT_NE(Manager(*ep_a), Manager(*ep_b));
  EXPECT_EQ(loads_, 2u);
#ifdef QNN_HTP_CONTEXT_INIT_ACCELERATION_AVAILABLE
  ctx_.session_config.erase(EPKey("device_id"));
  ctx_.session_config[EPKey("htp_context_init_acceleration")] = "1";
  ContextGraph c("c", input_, output_);
  auto ep_c = NewEp();
  Capability(*ep_c, c);
  ASSERT_EQ(Compile(*ep_c, c), nullptr);
  EXPECT_NE(Manager(*ep_a), Manager(*ep_c));
  EXPECT_EQ(loads_, 3u);
#endif
}

TEST_F(SharedContextLoadTest, StopSharingConsumesBeforeClearingAndKeepsActivePeers) {
  ContextGraph a("a", input_, output_), b("b", input_, output_), c("c", input_, output_);
  auto ep_a = NewEp();
  Capability(*ep_a, a);
  ASSERT_EQ(Compile(*ep_a, a), nullptr);
  ctx_.session_config["ep.stop_share_ep_contexts"] = "1";
  auto ep_b = NewEp();
  Capability(*ep_b, b);
  ASSERT_EQ(Compile(*ep_b, b), nullptr);
  EXPECT_EQ(loads_, 1u);
  EXPECT_EQ(frees_, 0u);
  ctx_.session_config["ep.stop_share_ep_contexts"] = "0";
  auto ep_c = NewEp();
  Capability(*ep_c, c);
  ASSERT_EQ(Compile(*ep_c, c), nullptr);
  EXPECT_EQ(loads_, 2u);
}

TEST_F(SharedContextLoadTest, FactoryReleasesUnusedModels) {
  ContextGraph a("a", input_, output_);
  auto ep = NewEp();
  Capability(*ep, a);
  ASSERT_EQ(Compile(*ep, a), nullptr);
  std::weak_ptr<qnn::QnnBackendManager> manager = Manager(*ep);
  ep.reset();
  EXPECT_FALSE(manager.expired());
  factory_.reset();
  EXPECT_TRUE(manager.expired());
  EXPECT_EQ(frees_, 1u);
}

}  // namespace
#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
