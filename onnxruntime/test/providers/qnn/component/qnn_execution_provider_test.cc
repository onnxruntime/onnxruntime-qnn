// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component tests for QnnEp configuration, compatibility and shape-contract initialization.
// Tests use stubbed APIs or deliberate setup failures; no real QNN backend is required.
// Shape cases use public Model Editor load-only views, not initialized execution sessions.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/onnx_ctx_model_helper.h"
#include "core/providers/qnn/builder/qnn_model.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_contract.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_inference.h"
#include "core/providers/qnn/builder/shape_inference/qnn_shape_ort_adapter.h"
#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/qnn_execution_provider.h"
#include "core/providers/qnn/qnn_provider_factory.h"
#include "core/providers/qnn/runtime/qnn/qnn_backend_manager.h"
#include "core/providers/qnn/shared_context.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/stub_backend_manager.h"

namespace onnxruntime {
namespace test {

static_assert(!std::is_copy_constructible_v<qnn::QnnEpShape>);
static_assert(!std::is_move_constructible_v<qnn::QnnEpShape>);
static_assert(!std::is_copy_constructible_v<qnn::QnnModelShape>);
static_assert(!std::is_move_constructible_v<qnn::QnnModelShape>);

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

// Group 14: shape-contract initialization errors using fake graphs.
// Capability mismatches keep declarations; accepted partition or artifact failures
// propagate through Compile and fail session initialization.

namespace {

struct QnnEpShapeTag {
  using type = qnn::QnnEpShape QnnEp::*;
  friend type GetQnnEpPrivateMember(QnnEpShapeTag);
};
template struct QnnEpPrivateMember<QnnEpShapeTag, &QnnEp::shape_>;

struct BuildPartitionShapeContractTag {
  using type = Ort::Status (qnn::QnnEpShape::*)(const OrtApi&, const OrtGraph&, const OrtNode&,
                                                qnn::shape::InferenceContext&, qnn::shape::ShapeContract&,
                                                qnn::QnnBackendType, const Ort::Logger&);
  friend type GetQnnEpPrivateMember(BuildPartitionShapeContractTag);
};
template struct QnnEpPrivateMember<BuildPartitionShapeContractTag, &qnn::QnnEpShape::BuildPartitionShapeContract>;

struct ShapeCapabilityContextTag {
  using type = std::unique_ptr<qnn::shape::InferenceContext> qnn::QnnEpShape::*;
  friend type GetQnnEpPrivateMember(ShapeCapabilityContextTag);
};
template struct QnnEpPrivateMember<ShapeCapabilityContextTag, &qnn::QnnEpShape::capability_context>;

struct ShapeSnapshotTag {
  using type = std::optional<qnn::shape::InferenceSnapshot> qnn::QnnEpShape::*;
  friend type GetQnnEpPrivateMember(ShapeSnapshotTag);
};
template struct QnnEpPrivateMember<ShapeSnapshotTag, &qnn::QnnEpShape::snapshot>;

struct ShapeSignatureTag {
  using type = qnn::shape::CompileSignature qnn::QnnEpShape::*;
  friend type GetQnnEpPrivateMember(ShapeSignatureTag);
};
template struct QnnEpPrivateMember<ShapeSignatureTag, &qnn::QnnEpShape::signature>;

struct ShapeAdapterTag {
  using type = std::unique_ptr<qnn::OrtShapeInference> qnn::QnnEpShape::*;
  friend type GetQnnEpPrivateMember(ShapeAdapterTag);
};
template struct QnnEpPrivateMember<ShapeAdapterTag, &qnn::QnnEpShape::standard_inference>;

auto& GetShapeCapabilityContext(qnn::QnnEpShape& state) {
  return state.*GetQnnEpPrivateMember(ShapeCapabilityContextTag{});
}
auto& GetShapeSnapshot(qnn::QnnEpShape& state) {
  return state.*GetQnnEpPrivateMember(ShapeSnapshotTag{});
}
auto& GetShapeSignature(qnn::QnnEpShape& state) {
  return state.*GetQnnEpPrivateMember(ShapeSignatureTag{});
}
auto& GetShapeAdapter(qnn::QnnEpShape& state) {
  return state.*GetQnnEpPrivateMember(ShapeAdapterTag{});
}

struct EpLoggerTag {
  using type = const Ort::Logger QnnEp::*;
  friend type GetQnnEpPrivateMember(EpLoggerTag);
};
template struct QnnEpPrivateMember<EpLoggerTag, &QnnEp::logger_>;

struct GetOnnxGraphCapabilityTag {
  using type = OrtStatus* (QnnEp::*)(const OrtGraph*, OrtEpGraphSupportInfo*, size_t, bool, bool);
  friend type GetQnnEpPrivateMember(GetOnnxGraphCapabilityTag);
};
template struct QnnEpPrivateMember<GetOnnxGraphCapabilityTag, &QnnEp::GetOnnxGraphCapability>;

struct QnnBackendManagerTag {
  using type = std::shared_ptr<qnn::QnnBackendManager> QnnEp::*;
  friend type GetQnnEpPrivateMember(QnnBackendManagerTag);
};
template struct QnnEpPrivateMember<QnnBackendManagerTag, &QnnEp::qnn_backend_manager_>;

struct BackendManagerTag {
  using type = std::shared_ptr<qnn::IBackendManager> QnnEp::*;
  friend type GetQnnEpPrivateMember(BackendManagerTag);
};
template struct QnnEpPrivateMember<BackendManagerTag, &QnnEp::backend_manager_>;

struct ArtifactSignatureErrorTag {
  using type = std::string QnnEp::*;
  friend type GetQnnEpPrivateMember(ArtifactSignatureErrorTag);
};
template struct QnnEpPrivateMember<ArtifactSignatureErrorTag, &QnnEp::artifact_signature_error_>;

struct CompileOnnxModelTag {
  using type = OrtStatus* (QnnEp::*)(const OrtGraph**, const OrtNode**, size_t, OrtNodeComputeInfo**,
                                     const qnn::HtpGraphConfigs_t&, bool);
  friend type GetQnnEpPrivateMember(CompileOnnxModelTag);
};
template struct QnnEpPrivateMember<CompileOnnxModelTag, &QnnEp::CompileOnnxModel>;

struct ReloadCompiledContextTag {
  using type = OrtStatus* (QnnEp::*)(const OrtGraph**, const OrtNode**, size_t);
  friend type GetQnnEpPrivateMember(ReloadCompiledContextTag);
};
template struct QnnEpPrivateMember<ReloadCompiledContextTag, &QnnEp::ReloadCompiledContext>;

struct TensorNameOverridesTag {
  using type = std::unordered_map<std::string, std::string> QnnEp::*;
  friend type GetQnnEpPrivateMember(TensorNameOverridesTag);
};
template struct QnnEpPrivateMember<TensorNameOverridesTag, &QnnEp::tensor_name_overrides_>;

struct QnnModelsTag {
  using type = qnn::QnnModelLookupTable QnnEp::*;
  friend type GetQnnEpPrivateMember(QnnModelsTag);
};
template struct QnnEpPrivateMember<QnnModelsTag, &QnnEp::qnn_models_>;

struct PrepareOnlyTag {
  using type = bool QnnEp::*;
  friend type GetQnnEpPrivateMember(PrepareOnlyTag);
};
template struct QnnEpPrivateMember<PrepareOnlyTag, &QnnEp::prepare_only_>;

struct PrepareAndLoadTag {
  using type = bool QnnEp::*;
  friend type GetQnnEpPrivateMember(PrepareAndLoadTag);
};
template struct QnnEpPrivateMember<PrepareAndLoadTag, &QnnEp::prepare_and_load_>;

// Adds the graph-walk stubs the shape adapter needs on top of the EP ctor stubs.
void InstallShapeGraphStubs(EpStubContext& ctx) {
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  ctx.stub_ort_api.GetOnnxTypeFromTypeInfo = [](const OrtTypeInfo*, ONNXType* out) noexcept -> OrtStatus* {
    *out = ONNX_TYPE_TENSOR;
    return nullptr;
  };
  ctx.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo*, bool* out) noexcept -> OrtStatus* {
    *out = false;
    return nullptr;
  };
}

// x -> <op> -> y, used both as a full graph and as a fused partition view.
struct ShapeTestGraph {
  FakeValueInfo x;
  FakeValueInfo y;
  FakeGraph graph;
  FakeNode fused;

  ShapeTestGraph(const std::string& op, std::vector<int64_t> x_shape, std::vector<int64_t> y_shape)
      : x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::move(x_shape)},
        y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::move(y_shape)} {
    graph.nodes.push_back(FakeNode{"node", op, "", 13, {&x}, {&y}});
    graph.inputs = {&x};
    graph.outputs = {&y};
    fused = FakeNode{"QNNExecutionProvider_QNN_0", "QNN_fused", "", 1, {&x}, {&y}};
  }
};

// Keep real type objects so the production Model Editor adapter can infer missing shapes.
// Only the callback graph/node walk is fake; ordinary inference and its API calls are real.
struct ShapeTestValue : FakeValueInfo {
  Ort::TypeInfo type_info{nullptr};

  ShapeTestValue(const std::string& name, std::optional<std::vector<int64_t>> dims)
      : FakeValueInfo{name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, dims.value_or(std::vector<int64_t>{})} {
    const OrtApi& api = Ort::GetApi();
    OrtTensorTypeAndShapeInfo* raw = nullptr;
    Ort::ThrowOnError(api.CreateTensorTypeAndShapeInfo(&raw));
    Ort::TensorTypeAndShapeInfo tensor(raw);
    Ort::ThrowOnError(api.SetTensorElementType(tensor, elem_type));
    if (dims) {
      Ort::ThrowOnError(api.SetDimensions(tensor, dims->data(), dims->size()));
    }
    type_info = Ort::TypeInfo::CreateTensorInfo(tensor.GetConst());
  }

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(ShapeTestValue);
  ShapeTestValue(ShapeTestValue&&) = default;
  ShapeTestValue& operator=(ShapeTestValue&&) = default;
};

void InstallRealShapeTypeStubs(EpStubContext& ctx) {
  const OrtApi& api = Ort::GetApi();
  ctx.stub_ort_api = api;
  InstallShapeGraphStubs(ctx);
  ctx.stub_ort_api.CreateStatus = api.CreateStatus;
  ctx.stub_ort_api.ReleaseStatus = api.ReleaseStatus;
  ctx.stub_ort_api.GetErrorCode = api.GetErrorCode;
  ctx.stub_ort_api.GetErrorMessage = api.GetErrorMessage;
  ctx.stub_ort_api.ReleaseTypeInfo = api.ReleaseTypeInfo;
  ctx.stub_ort_api.ReleaseTensorTypeAndShapeInfo = api.ReleaseTensorTypeAndShapeInfo;
  ctx.stub_ort_api.GetValueInfoTypeInfo = [](const OrtValueInfo* value, const OrtTypeInfo** out) noexcept -> OrtStatus* {
    *out = reinterpret_cast<const ShapeTestValue*>(value)->type_info;
    return nullptr;
  };
  ctx.stub_ort_api.GetOnnxTypeFromTypeInfo = api.GetOnnxTypeFromTypeInfo;
  ctx.stub_ort_api.CastTypeInfoToTensorInfo = api.CastTypeInfoToTensorInfo;
  ctx.stub_ort_api.GetTensorElementType = api.GetTensorElementType;
  ctx.stub_ort_api.GetDimensionsCount = api.GetDimensionsCount;
  ctx.stub_ort_api.GetDimensions = api.GetDimensions;
  ctx.stub_ort_api.GetSymbolicDimensions = api.GetSymbolicDimensions;
  ctx.stub_ort_api.TensorTypeAndShape_HasShape = api.TensorTypeAndShape_HasShape;
  ctx.stub_ort_api.Node_GetEpName = [](const OrtNode*, const char** out) noexcept -> OrtStatus* {
    *out = "";
    return nullptr;
  };
  ctx.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* value, bool* out) noexcept -> OrtStatus* {
    *out = reinterpret_cast<const ShapeTestValue*>(value)->name == "y";
    return nullptr;
  };
}

}  // namespace

class QnnUnit_ShapePipelineTest : public QnnUnit_ExecutionProviderTest {
 public:
  QnnUnit_ShapePipelineTest() = default;
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnUnit_ShapePipelineTest);

 protected:
  void SetUp() override {
    QnnUnit_ExecutionProviderTest::SetUp();
    current_ = this;
    ctx_.session_config["session.disable_cpu_ep_fallback"] = "1";
    ctx_.session_config[EPKey("offload_graph_io_quantization")] = "0";
    factory_ = MakeFactory(ctx_);
    ep_ = MakeEp(*factory_, ctx_);
    InstallRealShapeTypeStubs(ctx_);
    ctx_.stub_ort_api.CreateOpAttr = [](const char* name, const void* data, int count, OrtOpAttrType type,
                                        OrtOpAttr** attr) noexcept -> OrtStatus* {
      if (qnn::SHAPE_CONTRACT == name) {
        EXPECT_EQ(type, ORT_OP_ATTR_STRING);
        current_->exported_contract_ = std::string(static_cast<const char*>(data), static_cast<size_t>(count));
      }
      return OrtGetApiBase()->GetApi(ORT_API_VERSION)->CreateOpAttr(name, data, count, type, attr);
    };
#if defined(_WIN32) && QNN_ARCH_ARM64
    (*ep_).*GetQnnEpPrivateMember(GraphPrepareThreadsTag{}) = 1;
#endif
    use_ = std::make_unique<UseGlobalEpStubs>(ctx_);
    backend_ = std::make_unique<StubBackendManager>(ctx_.MakeApiPtrs(), logger_);
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    auto manager = std::shared_ptr<qnn::QnnBackendManager>(backend_->GetMutable(), [](auto*) {});
    (*ep_).*GetQnnEpPrivateMember(QnnBackendManagerTag{}) = manager;
    (*ep_).*GetQnnEpPrivateMember(BackendManagerTag{}) = manager;
    ASSERT_TRUE(backend_->GetMutable()->AddQnnContextHandle(&compile_context_).IsOK());
    x_.consumers = {&graph_.nodes[0]};
    y_.producer = &graph_.nodes[0];

    auto& sdk = backend_->QnnInterface();
    sdk.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
    sdk.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                         Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
      *graph = context;
      return QNN_SUCCESS;
    };
    sdk.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
    sdk.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
    sdk.graphFinalize = [](Qnn_GraphHandle_t, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) -> Qnn_ErrorHandle_t {
      ++current_->finalizations_;
      return QNN_SUCCESS;
    };
    sdk.contextFree = [](Qnn_ContextHandle_t context, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t {
      if (context == &current_->compile_context_) ++current_->compile_context_frees_;
      return QNN_SUCCESS;
    };
    sdk.contextGetBinarySize = [](Qnn_ContextHandle_t, uint64_t* size) -> Qnn_ErrorHandle_t {
      *size = 4;
      return QNN_SUCCESS;
    };
    sdk.contextGetBinary = [](Qnn_ContextHandle_t, void* buffer, uint64_t size, uint64_t* written) -> Qnn_ErrorHandle_t {
      EXPECT_EQ(size, 4u);
      std::memcpy(buffer, "test", 4);
      *written = 4;
      return QNN_SUCCESS;
    };
    sdk.contextCreateFromBinary = [](Qnn_BackendHandle_t, Qnn_DeviceHandle_t, const QnnContext_Config_t**,
                                     const void*, uint64_t, Qnn_ContextHandle_t* context, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t {
      EXPECT_EQ(current_->compile_context_frees_, 1u);
      *context = &current_->loaded_context_;
      return QNN_SUCCESS;
    };
    sdk.graphRetrieve = [](Qnn_ContextHandle_t context, const char*, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
      *graph = context;
      return QNN_SUCCESS;
    };

    auto& system = backend_->SystemInterface();
    system.systemContextCreate = [](QnnSystemContext_Handle_t* context) -> Qnn_ErrorHandle_t {
      *context = current_;
      return QNN_SUCCESS;
    };
    system.systemContextFree = [](QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
    system.systemContextGetBinaryInfo = [](QnnSystemContext_Handle_t, void*, uint64_t,
                                           const QnnSystemContext_BinaryInfo_t** info,
                                           Qnn_ContextBinarySize_t* size) -> Qnn_ErrorHandle_t {
      auto& test = *current_;
      test.input_tensor_.version = QNN_TENSOR_VERSION_1;
      test.input_tensor_.v1.name = "x";
      test.input_tensor_.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
      test.input_tensor_.v1.dataType = QNN_DATATYPE_FLOAT_32;
      test.input_tensor_.v1.rank = 2;
      test.input_tensor_.v1.dimensions = test.input_dims_.data();
      test.output_tensor_ = test.input_tensor_;
      test.output_tensor_.v1.name = "y";
      test.output_tensor_.v1.type = QNN_TENSOR_TYPE_APP_READ;
      test.output_tensor_.v1.dimensions = test.output_dims_.data();
      test.graph_info_.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
      auto& graph = test.graph_info_.graphInfoV1;
      graph.graphName = const_cast<char*>("shape_graph");
      graph.numGraphInputs = 1;
      graph.graphInputs = &test.input_tensor_;
      if (test.reorder_named_outputs_) {
        test.reordered_outputs_ = {test.output_tensor_, test.output_tensor_};
        test.reordered_outputs_[0].v1.name = "external_z";
        test.reordered_outputs_[0].v1.dimensions = test.input_dims_.data();
        test.reordered_outputs_[1].v1.name = "external_y";
        graph.numGraphOutputs = 2;
        graph.graphOutputs = test.reordered_outputs_.data();
      } else {
        graph.numGraphOutputs = 1;
        graph.graphOutputs = &test.output_tensor_;
      }
      test.binary_info_.version = QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1;
      test.binary_info_.contextBinaryInfoV1.numGraphs = 1;
      test.binary_info_.contextBinaryInfoV1.graphs = &test.graph_info_;
      *info = &test.binary_info_;
      *size = sizeof(test.binary_info_);
      return QNN_SUCCESS;
    };
    ctx_.stub_ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo*, const OrtNode* const*, size_t count,
                                                            const OrtNodeFusionOptions*) noexcept -> OrtStatus* {
      current_->claims_ += count;
      return nullptr;
    };
  }

  void TearDown() override {
    ep_.reset();
    backend_.reset();
    factory_.reset();
    use_.reset();
    current_ = nullptr;
    QnnUnit_ExecutionProviderTest::TearDown();
  }

  Ort::Status Compile(bool prepare_only = false, bool prepare_and_load = false) {
    Models().clear();
    (*ep_).*GetQnnEpPrivateMember(PrepareOnlyTag{}) = prepare_only;
    (*ep_).*GetQnnEpPrivateMember(PrepareAndLoadTag{}) = prepare_and_load;
    claims_ = 0;
    auto capability = GetQnnEpPrivateMember(GetOnnxGraphCapabilityTag{});
    Ort::Status status(((*ep_).*capability)(graph_.AsGraph(), nullptr, graph_.nodes.size(), false, true));
    if (!status.IsOK()) return status;
    EXPECT_EQ(claims_, graph_.nodes.size());
    const OrtGraph* graphs[] = {graph_.AsGraph()};
    const OrtNode* fused[] = {fused_.AsNode()};
    OrtNodeComputeInfo* info = nullptr;
    auto release_info = gsl::finally([this, &info]() {
      if (info) ep_->ReleaseNodeComputeInfos(ep_.get(), &info, 1);
    });
    return Ort::Status(((*ep_).*GetQnnEpPrivateMember(CompileOnnxModelTag{}))(
        graphs, fused, 1, &info, qnn::HtpGraphConfigs_t{}, false));
  }

  Ort::Status Reload() {
    const OrtGraph* graphs[] = {graph_.AsGraph()};
    const OrtNode* fused[] = {fused_.AsNode()};
    return Ort::Status(((*ep_).*GetQnnEpPrivateMember(ReloadCompiledContextTag{}))(graphs, fused, 1));
  }

  qnn::QnnModelLookupTable& Models() { return (*ep_).*GetQnnEpPrivateMember(QnnModelsTag{}); }

  Ort::Node Export() {
    exported_contract_.reset();
    const OrtNode* fused[] = {fused_.AsNode()};
    OrtNode* node = nullptr;
    unsigned char binary[] = {'t', 'e', 's', 't'};
    qnn::EpContextIoDispatch io;
    const OrtApi& api = *OrtGetApiBase()->GetApi(ORT_API_VERSION);
    Ort::ThrowOnError(qnn::CreateEPContextNodes(fused, 1, &node, ctx_.stub_ort_api, *api.GetModelEditorApi(),
                                                binary, sizeof(binary), "test", Models(), {}, true, 0, logger_,
                                                false, false, "QNNExecutionProvider", {}, false, io));
    return Ort::Node(node);
  }

  static thread_local QnnUnit_ShapePipelineTest* current_;
  ShapeTestValue x_{"x", std::vector<int64_t>{2, 3}};
  ShapeTestValue y_{"y", std::nullopt};
  FakeGraph graph_{{{"transpose", "Transpose", "", 13, {&x_}, {&y_}}}, {&x_}, {&y_}, {}};
  FakeNode fused_{"QNNExecutionProvider_QNN_0", "QNN_fused", "", 1, {&x_}, {&y_}};
  EpStubContext ctx_;
  Ort::Logger logger_{MakeNullLogger()};
  std::unique_ptr<UseGlobalEpStubs> use_;
  std::unique_ptr<QnnEpFactory> factory_;
  std::unique_ptr<StubBackendManager> backend_;
  std::unique_ptr<QnnEp> ep_;
  int compile_context_ = 0, loaded_context_ = 0;
  size_t claims_ = 0, finalizations_ = 0, compile_context_frees_ = 0;
  std::optional<std::string> exported_contract_;
  std::array<uint32_t, 2> input_dims_{2, 3}, output_dims_{3, 2};
  Qnn_Tensor_t input_tensor_ = QNN_TENSOR_INIT, output_tensor_ = QNN_TENSOR_INIT;
  bool reorder_named_outputs_ = false;
  std::array<Qnn_Tensor_t, 2> reordered_outputs_{};
  QnnSystemContext_GraphInfo_t graph_info_ = QNN_SYSTEM_CONTEXT_GRAPH_INFO_INIT;
  QnnSystemContext_BinaryInfo_t binary_info_{};
};
thread_local QnnUnit_ShapePipelineTest* QnnUnit_ShapePipelineTest::current_ = nullptr;

TEST_F(QnnUnit_ShapePipelineTest, NativeCompileExportsOwnedContract) {
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    auto status = Compile(mode == 1, mode == 2);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_EQ(Models().size(), 1u);
    const auto* contract = Models().begin()->second->GetShapeContract();
    ASSERT_NE(contract, nullptr);
    EXPECT_EQ(contract->version, 1);
    ASSERT_EQ(contract->signature.inputs.size(), 1u);
    EXPECT_EQ(contract->signature.inputs[0].dims, std::vector<int64_t>({2, 3}));
    EXPECT_EQ(qnn::shape::FixedShape(contract->outputs[0].dims), std::vector<int64_t>({3, 2}));
    ASSERT_EQ(contract->physical.size(), 2u);
    const std::string expected = qnn::shape::SerializeContract(*contract);
    ((*ep_).*GetQnnEpPrivateMember(QnnEpShapeTag{})).ResetCompileState();
    auto node = Export();
    ASSERT_TRUE(exported_contract_.has_value());
    const auto& encoded = *exported_contract_;
    EXPECT_EQ(encoded, expected);
    qnn::shape::ShapeContract restored;
    EXPECT_TRUE(qnn::shape::DeserializeContract(encoded, restored).IsOK());
    EXPECT_FALSE(qnn::shape::TensorFact::FromValueInfo(Ort::ConstValueInfo(y_.AsValueInfo())).rank_known);
  }
  EXPECT_EQ(finalizations_, 3u);
}

TEST_F(QnnUnit_ShapePipelineTest, NativeStaticCompileDoesNotExportContract) {
  y_ = ShapeTestValue("y", std::vector<int64_t>{3, 2});
  y_.producer = &graph_.nodes[0];
  auto status = Compile(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(Models().size(), 1u);
  EXPECT_EQ(Models().begin()->second->GetShapeContract(), nullptr);
  auto node = Export();
  EXPECT_FALSE(exported_contract_.has_value());
}

TEST_F(QnnUnit_ShapePipelineTest, ExportRejectsInvalidUtf8InContract) {
  auto status = Compile(/*prepare_only=*/true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  auto& model = *Models().begin()->second;
  ASSERT_NE(model.GetShapeContract(), nullptr);
  auto contract = *model.GetShapeContract();
  ASSERT_FALSE(contract.signature.inputs.empty());
  ASSERT_FALSE(contract.signature.inputs.front().symbols.empty());
  contract.signature.inputs.front().symbols.front() = std::string(1, static_cast<char>(0xff));
  status = model.AttachShapeContract(std::move(contract), qnn::QnnModel::PhysicalBindingMode::kVerify);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  try {
    auto node = Export();
    FAIL() << "Expected the exporter to reject the contract";
  } catch (const Ort::Exception& e) {
    EXPECT_EQ(e.GetOrtErrorCode(), ORT_EP_FAIL);
    EXPECT_NE(std::string(e.what()).find("could not serialize shape contract"), std::string::npos);
  }
  EXPECT_FALSE(exported_contract_.has_value());
}

TEST_F(QnnUnit_ShapePipelineTest, AcceptedPartitionRevalidationRejectsInitialization) {
  auto capability = GetQnnEpPrivateMember(GetOnnxGraphCapabilityTag{});
  Ort::Status status(((*ep_).*capability)(graph_.AsGraph(), nullptr, 1, false, true));
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(claims_, 1u);
  auto& shape = (*ep_).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  ASSERT_TRUE(GetShapeSnapshot(shape).has_value());
  GetShapeSnapshot(shape)->facts.at({"main", "x"}).dims[0] = qnn::shape::Dim::Exact(4);
  const OrtGraph* graphs[] = {graph_.AsGraph()};
  const OrtNode* fused[] = {fused_.AsNode()};
  OrtNodeComputeInfo* info = nullptr;
  OrtNode* context_node = nullptr;
  auto release_info = gsl::finally([this, &info]() {
    if (info) ep_->ReleaseNodeComputeInfos(ep_.get(), &info, 1);
  });
  status = Ort::Status(ep_->Compile(ep_.get(), graphs, fused, 1, &info, &context_node));
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("failed revalidation"), std::string::npos);
  EXPECT_EQ(finalizations_, 0u);
  EXPECT_TRUE(Models().empty());
  EXPECT_FALSE(GetShapeSnapshot(shape).has_value());
}

TEST_F(QnnUnit_ShapePipelineTest, PrepareAndLoadPreservesOwnedContract) {
  auto status = Compile(false, true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(Models().size(), 1u);
  const auto* contract = Models().begin()->second->GetShapeContract();
  ASSERT_NE(contract, nullptr);
  const auto expected = qnn::shape::SerializeContract(*contract);
  ((*ep_).*GetQnnEpPrivateMember(QnnEpShapeTag{})).ResetCompileState();
  status = Reload();
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(compile_context_frees_, 1u);
  ASSERT_EQ(Models().size(), 1u);
  const auto& model = *Models().begin()->second;
  ASSERT_NE(model.GetShapeContract(), nullptr);
  EXPECT_EQ(qnn::shape::SerializeContract(*model.GetShapeContract()), expected);
  EXPECT_EQ(model.GetOutputsInfo().at("y").shape_, std::vector<int64_t>({3, 2}));
  EXPECT_FALSE(qnn::shape::TensorFact::FromValueInfo(Ort::ConstValueInfo(y_.AsValueInfo())).rank_known);
}

TEST_F(QnnUnit_ShapePipelineTest, PrepareAndLoadMapsReorderedOutputsWithoutContract) {
  y_ = ShapeTestValue("y", std::vector<int64_t>{3, 2});
  ShapeTestValue z("z", std::vector<int64_t>{2, 3});
  graph_.nodes.push_back({"transpose_back", "Transpose", "", 13, {&y_}, {&z}, {}, 1});
  graph_.outputs.push_back(&z);
  fused_.outputs.push_back(&z);
  x_.consumers = {&graph_.nodes[0]};
  y_.producer = &graph_.nodes[0];
  y_.consumers = {&graph_.nodes[1]};
  z.producer = &graph_.nodes[1];

  auto status = Compile(false, true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(Models().size(), 1u);
  ASSERT_EQ(Models().begin()->second->GetShapeContract(), nullptr);

  (*ep_).*GetQnnEpPrivateMember(TensorNameOverridesTag{}) = {{"y", "external_y"}, {"z", "external_z"}};
  reorder_named_outputs_ = true;
  status = Reload();
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(Models().size(), 1u);
  const auto& model = *Models().begin()->second;
  EXPECT_EQ(model.GetShapeContract(), nullptr);
  EXPECT_EQ(model.GetOutputIndex("external_y"), 0u);
  EXPECT_EQ(model.GetOutputIndex("external_z"), 1u);
}

TEST_F(QnnUnit_ShapePipelineTest, PrepareAndLoadRejectsPhysicalMismatch) {
  auto status = Compile(false, true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  output_dims_ = {2, 3};  // Same bytes, different physical shape.
  status = Reload();
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("logical shape does not match physical output y"), std::string::npos);
  EXPECT_EQ(compile_context_frees_, 1u);
  EXPECT_TRUE(Models().empty());
}

TEST_F(QnnUnit_ShapePipelineTest, PrepareAndLoadRejectsMissingContract) {
  auto status = Compile(false, true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  Models().begin()->second->ClearShapeContract();
  status = Reload();
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("no owned shape contract"), std::string::npos);
  EXPECT_EQ(compile_context_frees_, 1u);
  EXPECT_TRUE(Models().empty());
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_Mismatch_KeepsDeclarationAndIsNotFatal) {
  ShapeTestValue x("x", std::vector<int64_t>{2, 3});
  ShapeTestValue y("y", std::vector<int64_t>{2, -1});
  ShapeTestValue good_y("y", std::vector<int64_t>{3, 2});
  FakeGraph bad{{{"transpose", "Transpose", "", 13, {&x}, {&y}}}, {&x}, {&y}, {}};
  FakeGraph good{{{"transpose", "Transpose", "", 13, {&x}, {&good_y}}}, {&x}, {&good_y}, {}};
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_WARNING;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  const auto log_message = ctx.stub_ort_api.Logger_LogMessage;
  InstallRealShapeTypeStubs(ctx);
  ctx.stub_ort_api.Logger_LogMessage = log_message;
  UseGlobalEpStubs use(ctx);
  auto& shape_state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& shape_logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  const auto& context = GetShapeCapabilityContext(shape_state);
  const auto& snapshot = GetShapeSnapshot(shape_state);

  // The unknown axis forces standard inference; [3,2] conflicts with declared axis 0.
  ctx.log_records.clear();
  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, bad.AsGraph(), shape_logger);
  ASSERT_NE(context, nullptr);
  ASSERT_EQ(context->Diagnostics().size(), 1u);
  EXPECT_EQ(context->Diagnostics()[0].severity, qnn::shape::InferenceSeverity::kMismatch);
  EXPECT_EQ(context->Diagnostics()[0].value_or_node, "transpose");
  EXPECT_NE(context->Diagnostics()[0].message.find("y: inferred [3,2]"), std::string::npos);
  ASSERT_TRUE(snapshot.has_value());
  const auto* fact = snapshot->Find({"main", "y"});
  ASSERT_NE(fact, nullptr);
  EXPECT_EQ(fact->dims, std::vector<qnn::shape::Dim>({qnn::shape::Dim::Exact(2), qnn::shape::Dim::Unknown()}));
  EXPECT_FALSE(fact->HasExactShape());
  EXPECT_EQ(y.type_info.GetTensorTypeAndShapeInfo().GetShape(), std::vector<int64_t>({2, -1}));
  ASSERT_EQ(ctx.log_records.size(), 1u);
  ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "Shape inference kept 1 graph declaration(s)");
  EXPECT_TRUE(((*ep).*GetQnnEpPrivateMember(ArtifactSignatureErrorTag{})).empty());

  ctx.log_records.clear();
  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, good.AsGraph(), shape_logger);
  EXPECT_EQ(context, nullptr);
  EXPECT_FALSE(snapshot.has_value());
  EXPECT_EQ(GetShapeAdapter(shape_state), nullptr);
  EXPECT_TRUE(GetShapeSignature(shape_state).inputs.empty());
  EXPECT_TRUE(ctx.log_records.empty());
  EXPECT_TRUE(((*ep).*GetQnnEpPrivateMember(ArtifactSignatureErrorTag{})).empty());
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_RebuildsEveryView) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  auto& shape_state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& shape_logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  const auto& context = GetShapeCapabilityContext(shape_state);

  // One capability pass is enough to publish facts.
  ShapeTestGraph first("Identity", {-1, 3}, {2, 6});
  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, first.graph.AsGraph(), shape_logger);
  ASSERT_NE(context, nullptr);
  const qnn::shape::InferenceContext* built = context.get();
  EXPECT_EQ(built->GetFact("y")->ExactShape(), std::vector<int64_t>({2, 6}));

  // Even an unchanged capability view is rebuilt; there is no inference-result cache.
  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, first.graph.AsGraph(), shape_logger);
  ASSERT_NE(context, nullptr);
  EXPECT_NE(context.get(), built);
  EXPECT_EQ(context->GetFact("y")->ExactShape(), std::vector<int64_t>({2, 6}));

  // A changed view rebuilds it; no stale facts survive.
  ShapeTestGraph changed("Identity", {-1, 5}, {2, 20});
  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, changed.graph.AsGraph(), shape_logger);
  ASSERT_NE(context, nullptr);
  EXPECT_EQ(context->GetFact("y")->ExactShape(), std::vector<int64_t>({2, 20}));

  ShapeTestGraph fixed("Identity", {4, 5}, {4, 5});
  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, fixed.graph.AsGraph(), shape_logger);
  EXPECT_EQ(context, nullptr);
  EXPECT_FALSE(GetShapeSnapshot(shape_state).has_value());
  EXPECT_EQ(GetShapeAdapter(shape_state), nullptr);
  EXPECT_TRUE(GetShapeSignature(shape_state).inputs.empty());

  shape_state.BuildCapabilityShapeContext(ctx.stub_ort_api, changed.graph.AsGraph(), shape_logger);
  ASSERT_NE(context, nullptr);
  EXPECT_EQ(context->GetFact("y")->ExactShape(), std::vector<int64_t>({2, 20}));
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_StaticSkipsInference) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  ctx.stub_ort_api.GetModelEditorApi = []() noexcept -> const OrtModelEditorApi* {
    ADD_FAILURE() << "static graphs must not invoke the inference adapter";
    return nullptr;
  };
  ctx.stub_ort_api.Node_GetNumAttributes = [](const OrtNode*, size_t* count) noexcept -> OrtStatus* {
    ADD_FAILURE() << "static graphs must not build an inference graph";
    *count = 0;
    return nullptr;
  };
  UseGlobalEpStubs use(ctx);
  auto& state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  for (const auto& dims : {std::vector<int64_t>{}, std::vector<int64_t>{0, 3}, std::vector<int64_t>{2, 3}}) {
    ShapeTestGraph graph("Identity", dims, dims);
    graph.graph.nodes[0].inputs.push_back(nullptr);
    EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
    state.BuildCapabilityShapeContext(ctx.stub_ort_api, graph.graph.AsGraph(), logger);
    EXPECT_EQ(state.GetCapabilityContext(), nullptr);
    EXPECT_FALSE(GetShapeSnapshot(state).has_value());
    EXPECT_TRUE(GetShapeSignature(state).inputs.empty());
    EXPECT_EQ(GetShapeAdapter(state), nullptr);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_CapturesInputSignature) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  ctx.stub_ort_api.GetSymbolicDimensions = [](const OrtTensorTypeAndShapeInfo* type, const char** dims,
                                              size_t count) noexcept -> OrtStatus* {
    const auto& value = *reinterpret_cast<const FakeValueInfo*>(type);
    for (size_t i = 0; i < count; ++i) {
      dims[i] = value.name == "x" && i == 0 ? "N" : "";
    }
    return nullptr;
  };
  ctx.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* type) noexcept {
    return reinterpret_cast<const FakeValueInfo*>(type)->name != "unknown";
  };
  UseGlobalEpStubs use(ctx);
  auto& state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  ShapeTestGraph graph("Identity", {-1, 3, 4}, {2, 3, 4});
  FakeValueInfo unknown{"unknown", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo scalar{"scalar", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  graph.graph.inputs.insert(graph.graph.inputs.end(), {&unknown, &scalar});
  for (int64_t dim : {-1, 2}) {
    graph.x.shape[0] = dim;
    state.BuildCapabilityShapeContext(ctx.stub_ort_api, graph.graph.AsGraph(), logger);
    const auto& inputs = GetShapeSignature(state).inputs;
    ASSERT_EQ(inputs.size(), 3u);
    EXPECT_EQ(inputs[0].dtype, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    EXPECT_TRUE(inputs[0].rank_known);
    EXPECT_EQ(inputs[0].dims, std::vector<int64_t>({dim, 3, 4}));
    EXPECT_EQ(inputs[0].symbols, std::vector<std::string>({"N", "", ""}));
    EXPECT_FALSE(inputs[1].rank_known);
    EXPECT_TRUE(inputs[2].rank_known);
    EXPECT_TRUE(inputs[1].dims.empty());
    EXPECT_TRUE(inputs[2].dims.empty());
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_CompletionOwnsHandoffLifetime) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  auto& state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  ShapeTestGraph graph("Identity", {-1, 3}, {2, 6});

  for (bool accepted : {false, true}) {
    SCOPED_TRACE(accepted);
    state.BuildCapabilityShapeContext(ctx.stub_ort_api, graph.graph.AsGraph(), logger);
    ASSERT_NE(state.GetCapabilityContext(), nullptr);
    ASSERT_TRUE(GetShapeSnapshot(state).has_value());
    ASSERT_FALSE(GetShapeSignature(state).inputs.empty());
    const auto* adapter = GetShapeAdapter(state).get();
    ASSERT_NE(adapter, nullptr);

    state.FinishCapability(accepted);
    EXPECT_EQ(state.GetCapabilityContext(), nullptr);
    EXPECT_EQ(GetShapeSnapshot(state).has_value(), accepted);
    EXPECT_EQ(GetShapeSignature(state).inputs.empty(), !accepted);
    EXPECT_EQ(GetShapeAdapter(state).get(), accepted ? adapter : nullptr);
    if (accepted) {
      const auto* fact = GetShapeSnapshot(state)->Find({"main", "y"});
      ASSERT_NE(fact, nullptr);
      EXPECT_EQ(fact->ExactShape(), std::vector<int64_t>({2, 6}));
    }

    state.FinishCapability(false);
    EXPECT_FALSE(GetShapeSnapshot(state).has_value());
    EXPECT_TRUE(GetShapeSignature(state).inputs.empty());
    EXPECT_EQ(GetShapeAdapter(state), nullptr);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_UnresolvedDeclarationsRequireHandling) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  for (const char* op : {"NonZero", "NonMaxSuppression", "Compress"}) {
    ShapeTestGraph graph(op, {2, 3}, {2, 6});
    EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger())) << op;
  }
  ShapeTestGraph graph("Identity", {-1, 3}, {2, 3});
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  graph.x.shape = {2, 3};
  graph.y.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  graph.y.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  ctx.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo*) noexcept { return false; };
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_StaticDataDependentDeclarationsKeepStaticPath) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  for (const char* op : {"NonZero", "NonMaxSuppression", "Compress", "Reshape"}) {
    ShapeTestGraph graph(op, {2, 3}, {2, 6});
    EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger())) << op;
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_StaticControlDeclarationsKeepStaticPath) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  FakeValueInfo control{"control", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}};
  for (const char* op : {"Reshape", "Expand", "Tile", "TopK", "Resize", "Slice", "Split", "Range", "ConstantOfShape", "OneHot", "Pad"}) {
    SCOPED_TRACE(op);
    ShapeTestGraph graph(op, {2, 3}, {2, 3});
    const bool all_controls = std::string(op) == "Range" || std::string(op) == "ConstantOfShape";
    if (all_controls) {
      graph.graph.nodes[0].inputs = {&control};
    } else if (std::string(op) == "Resize") {
      graph.graph.nodes[0].inputs.push_back(nullptr);
      graph.graph.nodes[0].inputs.push_back(&control);
    } else {
      graph.graph.nodes[0].inputs.push_back(&control);
    }
    ctx.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo*, bool* out) noexcept -> OrtStatus* {
      *out = false;
      return nullptr;
    };
    EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
    ctx.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* input, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(input)->name == "control";
      return nullptr;
    };
    EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_StaticSubgraphsKeepStaticPath) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  ShapeTestGraph graph("If", {2, 3}, {2, 3});
  ShapeTestGraph branch("Identity", {2, 3}, {2, 3});
  static const OrtGraph* nested = nullptr;
  nested = branch.graph.AsGraph();
  auto clear = gsl::finally([]() { nested = nullptr; });
  ctx.stub_ort_api.Node_GetNumSubgraphs = [](const OrtNode* node, size_t* count) noexcept -> OrtStatus* {
    *count = reinterpret_cast<const FakeNode*>(node)->op_type == "If" ? 1 : 0;
    return nullptr;
  };
  ctx.stub_ort_api.Node_GetSubgraphs = [](const OrtNode*, const OrtGraph** graphs, size_t,
                                          const char** names) noexcept -> OrtStatus* {
    graphs[0] = nested;
    names[0] = "then_branch";
    return nullptr;
  };
  EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  branch.x.shape = {-1, 3};
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  branch.x.shape = {2, 3};
  branch.y.shape = {2, -1};
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  branch.y.shape = {2, 3};
  EXPECT_FALSE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_UnreadableSubgraphsAndMetadataAreNotStatic) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  ShapeTestGraph graph("Identity", {2, 3}, {2, 3});
  ctx.stub_ort_api.Node_GetNumSubgraphs = [](const OrtNode*, size_t* count) noexcept -> OrtStatus* {
    *count = 1;
    return nullptr;
  };
  ctx.stub_ort_api.Node_GetSubgraphs = [](const OrtNode*, const OrtGraph** graphs, size_t,
                                          const char** names) noexcept -> OrtStatus* {
    graphs[0] = nullptr;
    names[0] = "body";
    return nullptr;
  };
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
  ctx.stub_ort_api.GetValueInfoTypeInfo = [](const OrtValueInfo*, const OrtTypeInfo**) noexcept -> OrtStatus* {
    return Ort::GetApi().CreateStatus(ORT_FAIL, "unreadable type");
  };
  EXPECT_TRUE(qnn::HasNonStaticTensorMetadata(*graph.graph.AsGraph(), MakeNullLogger()));
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCapability_MissingFactsReachSupportAndCompose) {
  ShapeTestValue x("x", std::vector<int64_t>{2, 3});
  ShapeTestValue t("t", std::nullopt);
  ShapeTestValue y("y", std::nullopt);
  FakeGraph graph{{{"transpose", "Transpose", "", 13, {&x}, {&t}},
                   {"relu", "Relu", "", 13, {&t}, {&y}}},
                  {&x},
                  {&y},
                  {}};
  graph.nodes[1].id = 1;
  x.consumers = {&graph.nodes[0]};
  t.producer = &graph.nodes[0];
  t.consumers = {&graph.nodes[1]};
  y.producer = &graph.nodes[1];
  FakeNode fused{"QNNExecutionProvider_QNN_0", "QNN_fused", "", 1, {&x}, {&y}};
  EpStubContext ctx;
  ctx.session_config["session.disable_cpu_ep_fallback"] = "1";
  ctx.session_config[EPKey("offload_graph_io_quantization")] = "0";
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  const OrtApi saved_api = ctx.stub_ort_api;
  auto restore_api = gsl::finally([&]() { ctx.stub_ort_api = saved_api; });
  InstallRealShapeTypeStubs(ctx);
  UseGlobalEpStubs use(ctx);
  ASSERT_FALSE(qnn::shape::TensorFact::FromValueInfo(Ort::ConstValueInfo(t.AsValueInfo())).rank_known);
  ASSERT_FALSE(qnn::shape::TensorFact::FromValueInfo(Ort::ConstValueInfo(y.AsValueInfo())).rank_known);

  const Ort::Logger logger = MakeNullLogger();
  StubBackendManager backend(ctx.MakeApiPtrs(), logger);
  backend.BackendType() = qnn::QnnBackendType::HTP;
  auto shared_backend = std::shared_ptr<qnn::QnnBackendManager>(backend.GetMutable(), [](auto*) {});
  (*ep).*GetQnnEpPrivateMember(QnnBackendManagerTag{}) = shared_backend;
  (*ep).*GetQnnEpPrivateMember(BackendManagerTag{}) = shared_backend;
  auto release_ep = gsl::finally([&]() { ep.reset(); });
  int context_token = 0;
  ASSERT_TRUE(backend.GetMutable()->AddQnnContextHandle(&context_token).IsOK());
  backend.QnnInterface().backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  backend.QnnInterface().contextFree = [](Qnn_ContextHandle_t, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  backend.QnnInterface().graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                          Qnn_GraphHandle_t* out) -> Qnn_ErrorHandle_t {
    *out = context;
    return QNN_SUCCESS;
  };
  backend.QnnInterface().tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  static size_t composed_nodes;
  composed_nodes = 0;
  backend.QnnInterface().graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    ++composed_nodes;
    return QNN_SUCCESS;
  };
  static size_t claimed_nodes;
  claimed_nodes = 0;
  ctx.stub_ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo*, const OrtNode* const*, size_t count,
                                                         const OrtNodeFusionOptions*) noexcept -> OrtStatus* {
    claimed_nodes += count;
    return nullptr;
  };
  const auto capability = GetQnnEpPrivateMember(GetOnnxGraphCapabilityTag{});
  Ort::Status status(((*ep).*capability)(graph.AsGraph(), nullptr, graph.nodes.size(), false, true));
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(claimed_nodes, 2u);
  EXPECT_EQ(((*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{})).GetCapabilityContext(), nullptr);
  const auto& snapshot = GetShapeSnapshot((*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{}));
  ASSERT_TRUE(snapshot.has_value());
  ASSERT_NE(snapshot->Find({"main", "t"}), nullptr);
  EXPECT_EQ(snapshot->Find({"main", "t"})->ExactShape(), std::vector<int64_t>({3, 2}));

  const qnn::shape::RuleRegistry registry;
  qnn::OrtShapeInference adapter(ctx.stub_ort_api);
  qnn::shape::InferenceContext partition(registry, std::ref(adapter));
  qnn::shape::ShapeContract contract;
  auto& shape_state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& shape_logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  status = (shape_state.*GetQnnEpPrivateMember(BuildPartitionShapeContractTag{}))(ctx.stub_ort_api, *graph.AsGraph(), *fused.AsNode(), partition, contract,
                                                                                  qnn::QnnBackendType::HTP, shape_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(contract.outputs.size(), 1u);
  EXPECT_EQ(qnn::shape::FixedShape(contract.outputs[0].dims), std::vector<int64_t>({3, 2}));
  qnn::QnnModel model(backend.GetMutable(), ctx.MakeApiPtrs());
  std::vector<std::string> inputs{"x"};
  std::vector<std::string> outputs{"y"};
  qnn::ModelSettings settings;
  qnn::QnnModelContext composition{*graph.AsGraph(), *fused.AsNode(), logger,
                                   &inputs, &outputs, &settings};
  composition.shape_context = &partition;
  composition.shape_contract = &contract;
  status = model.ComposeGraph(composition);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(composed_nodes, 2u);
  EXPECT_EQ(model.GetOutputsInfo().at("y").shape_, std::vector<int64_t>({3, 2}));
  EXPECT_FALSE(qnn::shape::TensorFact::FromValueInfo(Ort::ConstValueInfo(y.AsValueInfo())).rank_known);

  // A partition input may be an inferred intermediate, not a Session input.
  FakeGraph downstream{{{"relu", "Relu", "", 13, {&t}, {&y}}}, {&t}, {&y}, {}};
  FakeNode downstream_fused{"QNN_downstream", "QNN_fused", "", 1, {&t}, {&y}};
  qnn::shape::InferenceContext downstream_context(registry, std::ref(adapter));
  qnn::shape::ShapeContract downstream_contract;
  status = (shape_state.*GetQnnEpPrivateMember(BuildPartitionShapeContractTag{}))(ctx.stub_ort_api, *downstream.AsGraph(), *downstream_fused.AsNode(),
                                                                                  downstream_context, downstream_contract, qnn::QnnBackendType::HTP,
                                                                                  shape_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  qnn::QnnModel downstream_model(backend.GetMutable(), ctx.MakeApiPtrs());
  std::vector<std::string> downstream_inputs{"t"};
  qnn::QnnModelContext downstream_composition{*downstream.AsGraph(), *downstream_fused.AsNode(), logger,
                                              &downstream_inputs, &outputs, &settings};
  downstream_composition.shape_contract = &downstream_contract;
  status = downstream_model.SetGraphInputOutputInfo(downstream_composition);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("Input rank is unresolved"), std::string::npos);
  downstream_composition.shape_context = &downstream_context;
  status = downstream_model.ComposeGraph(downstream_composition);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(downstream_model.GetInputsInfo().at("t").shape_, std::vector<int64_t>({3, 2}));

  // QAIRT delegates to the same capability walk without the native-only inference view.
  claimed_nodes = 0;
  OrtStatus* unrefined = ((*ep).*capability)(graph.AsGraph(), nullptr, graph.nodes.size(), false, false);
  if (unrefined != nullptr) ctx.stub_ort_api.ReleaseStatus(unrefined);
  EXPECT_EQ(claimed_nodes, 0u);
  EXPECT_FALSE(snapshot.has_value());
  EXPECT_EQ(GetShapeAdapter(shape_state), nullptr);

  // A later zero-claim view must not retain the previous handoff or compile-only context.
  graph.nodes[0].op_type = "UnsupportedShapeTestOp";
  graph.nodes[1].op_type = "UnsupportedShapeTestOp";
  status = Ort::Status(((*ep).*capability)(graph.AsGraph(), nullptr, graph.nodes.size(), false, true));
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_FALSE(snapshot.has_value());
  EXPECT_EQ(((*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{})).GetCapabilityContext(), nullptr);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeSignature_UnusedUnknownRankIsNotAnExecutedScalar) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  ctx.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* info) noexcept {
    return reinterpret_cast<const FakeValueInfo*>(info)->name != "unused";
  };
  ctx.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo*, bool* out) noexcept -> OrtStatus* {
    *out = false;
    return nullptr;
  };
  UseGlobalEpStubs use(ctx);
  FakeValueInfo x{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo unused{"unused", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo y{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  qnn::shape::ShapeContract contract;
  contract.signature.inputs = {{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}, {}},
                               {"unused", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}, {}, false}};
  FakeOpAttr attr = FakeOpAttr::MakeString("qnn_shape_contract", qnn::shape::SerializeContract(contract));
  FakeGraph graph{{{"context", "EPContext", "com.microsoft", 1, {&x}, {&y}, {{"qnn_shape_contract", &attr}}}},
                  {&x, &unused},
                  {&y},
                  {}};
  EXPECT_TRUE(qnn::ValidateArtifactSignatures(graph.AsGraph()).IsOK());
  unused.consumers = {&graph.nodes[0]};
  Ort::Status status = qnn::ValidateArtifactSignatures(graph.AsGraph());
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("not an unused input"), std::string::npos);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeSignature_RejectsDtypeAndRankMismatch) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  ctx.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo*, bool* out) noexcept -> OrtStatus* {
    *out = false;
    return nullptr;
  };
  ctx.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* info) noexcept {
    return reinterpret_cast<const FakeValueInfo*>(info)->name != "unknown";
  };
  UseGlobalEpStubs use(ctx);
  for (auto input : std::vector<FakeValueInfo>{{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, 3}},
                                               {"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {6}},
                                               {"unknown", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}}}) {
    SCOPED_TRACE(input.name);
    qnn::shape::ShapeContract contract;
    contract.signature.inputs = {{input.name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}, {}}};
    auto attr = FakeOpAttr::MakeString("qnn_shape_contract", qnn::shape::SerializeContract(contract));
    FakeGraph graph{{{"context", "EPContext", "com.microsoft", 1, {&input}, {}, {{"qnn_shape_contract", &attr}}}},
                    {&input},
                    {},
                    {}};
    const auto status = qnn::ValidateArtifactSignatures(graph.AsGraph());
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find(input.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                ? "dtype does not match"
                                                : "rank does not match"),
              std::string::npos);
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapePartition_ReadFailure_RequiresExactFusedIo) {
  EpStubContext ctx;
  ctx.log_severity = ORT_LOGGING_LEVEL_WARNING;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  ctx.stub_ort_api.Graph_GetNodes = [](const OrtGraph*, const OrtNode**, size_t) noexcept -> OrtStatus* {
    return Ort::GetApi().CreateStatus(ORT_FAIL, "partition nodes unreadable");
  };
  auto& shape_state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& shape_logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  const qnn::shape::RuleRegistry registry;

  for (const std::string& unresolved : {std::string{}, std::string{"input"}, std::string{"output"}}) {
    SCOPED_TRACE(unresolved);
    ShapeTestGraph graph("Identity", {2, 3}, {2, 3});
    if (unresolved == "input") {
      graph.x.shape[0] = -1;
    } else if (unresolved == "output") {
      graph.y.shape[0] = -1;
    }
    ctx.log_records.clear();
    qnn::shape::InferenceContext partition(registry);
    qnn::shape::ShapeContract contract;
    Ort::Status status = (shape_state.*GetQnnEpPrivateMember(BuildPartitionShapeContractTag{}))(ctx.stub_ort_api, *graph.graph.AsGraph(),
                                                                                                *graph.fused.AsNode(), partition, contract,
                                                                                                qnn::QnnBackendType::HTP, shape_logger);
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "using exact fused-node metadata");
    ExpectLogged(ctx, ORT_LOGGING_LEVEL_WARNING, "partition nodes unreadable");
    EXPECT_EQ(partition.GetFact("x"), nullptr);
    if (unresolved.empty()) {
      ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
      EXPECT_TRUE(contract.Validate().IsOK());
      EXPECT_EQ(contract.graph_name, graph.fused.name);
      EXPECT_EQ(contract.backend, "htp");
      ASSERT_EQ(contract.inputs.size(), 1u);
      ASSERT_EQ(contract.outputs.size(), 1u);
      EXPECT_EQ(qnn::shape::FixedShape(contract.inputs[0].dims), std::vector<int64_t>({2, 3}));
      EXPECT_EQ(qnn::shape::FixedShape(contract.outputs[0].dims), std::vector<int64_t>({2, 3}));
    } else {
      ASSERT_FALSE(status.IsOK());
      EXPECT_NE(status.GetErrorMessage().find(unresolved == "input" ? "input x axis 0" : "non-static output: y"),
                std::string::npos)
          << status.GetErrorMessage();
    }
  }
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapePartition_InheritedContradictionRejectedDuringCompile) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  auto& shape_state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& shape_logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  auto& snapshot = GetShapeSnapshot(shape_state);
  const qnn::shape::RuleRegistry registry;
  ShapeTestGraph partition("Identity", {2, 3}, {2, 3});

  // A consistent snapshot yields an owned exact-static contract.
  {
    qnn::shape::InferenceContext full(registry);
    qnn::shape::ShapeInferenceGraph full_graph;
    full_graph.scope = "main";
    full_graph.input_names = {"x"};
    qnn::shape::TensorFact x;
    x.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    x.rank_known = true;
    x.dims = {qnn::shape::Dim::Exact(2), qnn::shape::Dim::Exact(3)};
    full_graph.declared["x"] = x;
    ASSERT_TRUE(full.Build(full_graph).IsOK());
    snapshot = full.Snapshot();
  }
  {
    qnn::shape::InferenceContext partition_ctx(registry);
    qnn::shape::ShapeContract contract;
    Ort::Status ok = (shape_state.*GetQnnEpPrivateMember(BuildPartitionShapeContractTag{}))(ctx.stub_ort_api, *partition.graph.AsGraph(), *partition.fused.AsNode(),
                                                                                            partition_ctx, contract, qnn::QnnBackendType::HTP, shape_logger);
    ASSERT_TRUE(ok.IsOK()) << ok.GetErrorMessage();
    EXPECT_EQ(contract.graph_name, "QNNExecutionProvider_QNN_0");
    ASSERT_EQ(contract.outputs.size(), 1u);
    EXPECT_EQ(qnn::shape::FixedShape(contract.outputs[0].dims), std::vector<int64_t>({2, 3}));
  }

  // The accepted partition's view contradicts the inherited fact: initialization must fail.
  snapshot->facts[{"main", "x"}].dims[1] = qnn::shape::Dim::Exact(4);
  qnn::shape::InferenceContext partition_ctx(registry);
  qnn::shape::ShapeContract contract;
  Ort::Status status = (shape_state.*GetQnnEpPrivateMember(BuildPartitionShapeContractTag{}))(ctx.stub_ort_api, *partition.graph.AsGraph(), *partition.fused.AsNode(),
                                                                                              partition_ctx, contract, qnn::QnnBackendType::HTP, shape_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("failed revalidation"), std::string::npos) << status.GetErrorMessage();
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeRestore_InvalidContract_IsRejected) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  StubApiEnv env;
  StubBackendManager backend(env.api_ptrs, env.logger);
  qnn::QnnModel model(backend.GetMutable(), env.api_ptrs);
  ShapeTestGraph wrapper("EPContext", {2, 3}, {2, 3});

  auto restore_with = [&](const std::string& encoded) {
    FakeOpAttr attr = FakeOpAttr::MakeString("qnn_shape_contract", encoded);
    FakeNode ep_context = wrapper.graph.nodes[0];
    ep_context.attrs["qnn_shape_contract"] = &attr;
    Ort::Status status = qnn::RestoreShapeContract(model, *wrapper.graph.AsGraph(), *wrapper.fused.AsNode(),
                                                   *ep_context.AsNode(), "original_graph", "HTP", env.logger);
    return status.IsOK() ? std::string{} : status.GetErrorMessage();
  };

  EXPECT_NE(restore_with("{not json").find("[shape artifact]"), std::string::npos);
  EXPECT_NE(restore_with("").find("empty shape contract"), std::string::npos);

  qnn::shape::ShapeContract contract;
  contract.graph_name = "another_graph";
  contract.backend = "HTP";
  const std::string wrong_graph = restore_with(qnn::shape::SerializeContract(contract));
  EXPECT_NE(wrong_graph.find("contract belongs to graph 'another_graph'"), std::string::npos) << wrong_graph;

  contract.graph_name = "original_graph";
  contract.backend = "GPU";
  const std::string wrong_backend = restore_with(qnn::shape::SerializeContract(contract));
  EXPECT_NE(wrong_backend.find("contract was generated for backend GPU, not HTP"), std::string::npos) << wrong_backend;
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeRestore_StaticWithoutContract) {
  EpStubContext ctx;
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  StubApiEnv env;
  StubBackendManager backend(env.api_ptrs, env.logger);
  qnn::QnnModel model(backend.GetMutable(), env.api_ptrs);
  ShapeTestGraph wrapper("EPContext", {2, 3}, {2, 3});
  auto restore = [&]() {
    return qnn::RestoreShapeContract(model, *wrapper.graph.AsGraph(), *wrapper.fused.AsNode(),
                                     *wrapper.graph.nodes[0].AsNode(), "original_graph", "HTP", env.logger);
  };
  auto status = restore();
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(model.GetShapeContract(), nullptr);
  wrapper.y.shape = {2, -1};
  status = restore();
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("requires static I/O"), std::string::npos);
  wrapper.y.shape = {2, 3};
  wrapper.x.shape.clear();
  ctx.stub_ort_api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo* info) noexcept {
    return reinterpret_cast<const FakeValueInfo*>(info)->name != "x";
  };
  status = restore();
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.GetErrorMessage().find("requires static I/O: x"), std::string::npos);
}

TEST_F(QnnUnit_ExecutionProviderTest, ShapeCompileEarlyErrorReleasesCompileState) {
  EpStubContext ctx;
  auto factory = MakeFactory(ctx);
  auto ep = MakeEp(*factory, ctx);
  InstallShapeGraphStubs(ctx);
  UseGlobalEpStubs use(ctx);
  auto& state = (*ep).*GetQnnEpPrivateMember(QnnEpShapeTag{});
  const auto& logger = (*ep).*GetQnnEpPrivateMember(EpLoggerTag{});
  ShapeTestGraph graph("Identity", {-1, 3}, {2, 3});
  state.BuildCapabilityShapeContext(ctx.stub_ort_api, graph.graph.AsGraph(), logger);
  ASSERT_NE(state.GetCapabilityContext(), nullptr);
  ASSERT_TRUE(GetShapeSnapshot(state).has_value());
  ((*ep).*GetQnnEpPrivateMember(ArtifactSignatureErrorTag{})) = "[shape signature] test mismatch";
  auto* ep_ptr = static_cast<OrtEp*>(ep.get());
  OrtStatus* status = ep_ptr->Compile(ep_ptr, nullptr, nullptr, 0, nullptr, nullptr);
  ASSERT_NE(status, nullptr);
  EXPECT_EQ(reinterpret_cast<const StatusRecord*>(status)->code, ORT_EP_FAIL);
  EXPECT_EQ(reinterpret_cast<const StatusRecord*>(status)->msg, "[shape signature] test mismatch");
  ctx.stub_ort_api.ReleaseStatus(status);
  EXPECT_EQ(state.GetCapabilityContext(), nullptr);
  EXPECT_FALSE(GetShapeSnapshot(state).has_value());
  EXPECT_TRUE(GetShapeSignature(state).inputs.empty());
  EXPECT_EQ(GetShapeAdapter(state), nullptr);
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

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
