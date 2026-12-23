// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cstdlib>
#include <fstream>
#ifdef _WIN32
#include <windows.h>
#endif

#include <filesystem>
#include <random>
#include <string>
#include <variant>

#include "onnxruntime_session_options_config_keys.h"
#include "onnxruntime_lite_custom_op.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_c_api.h"

#include "nlohmann/json.hpp"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "gtest/gtest.h"
namespace onnxruntime {
namespace test {
// Construct before registering the EP library: each registration creates a factory
// that reads the domain variable. Restore the caller's value when the session ends.
class ScopedUdoDomain {
 public:
  explicit ScopedUdoDomain(const char* value) {
    const char* old = std::getenv("ORT_QNN_CUSTOM_OP_DOMAINS");
    if (old != nullptr) original_ = old;
    Set(value);
  }
  ~ScopedUdoDomain() { Set(original_ ? original_->c_str() : nullptr); }
  ScopedUdoDomain(const ScopedUdoDomain&) = delete;
  ScopedUdoDomain& operator=(const ScopedUdoDomain&) = delete;

 private:
  static void Set(const char* value) {
#ifdef _WIN32
    const int result = _putenv_s("ORT_QNN_CUSTOM_OP_DOMAINS", value ? value : "");
#else
    const int result = value ? setenv("ORT_QNN_CUSTOM_OP_DOMAINS", value, 1)
                             : unsetenv("ORT_QNN_CUSTOM_OP_DOMAINS");
#endif
    EXPECT_EQ(result, 0);
  }
  std::optional<std::string> original_;
};

constexpr std::string_view kUdoDomain = "udo_domain";
constexpr float kMyAddConstant = 2.0f;
constexpr float kOutputQuantScale = 4.0f / 255.0f;
constexpr float kOutputTolerance = 2.0f * kOutputQuantScale;
/*
The following is a custom op that registered in udo_domain for demo purpose.
The logic of MyAdd op is (y = x + c) where x is input and c is attribute.
*/
struct MyAdd {
  MyAdd(const OrtApi* ort_api, const OrtKernelInfo* info) {
    // 'constant' is optional; keep the default value (1.0) when the attribute is absent.
    OrtStatus* status = ort_api->KernelInfoGetAttribute_float(info, "constant", &constant_);
    if (status != nullptr) {
      ort_api->ReleaseStatus(status);
    }
  }
  Ort::Status Compute(const Ort::Custom::Tensor<float>& X,
                      Ort::Custom::Tensor<float>* Y) {
    const std::vector<int64_t>& shape = X.Shape();
    const float* input_data = X.Data();
    float* output_data = Y->Allocate(shape);
    for (int i = 0; i < X.NumberOfElement(); i++) {
      output_data[i] = input_data[i] + constant_;
    }
    return Ort::Status{nullptr};
  }
  static Ort::Status InferOutputShape(Ort::ShapeInferContext& ctx) {
    Ort::ShapeInferContext::Shape shape = ctx.GetInputShape(0);
    ctx.SetOutputShape(0, shape);
    return Ort::Status{nullptr};
  }
  float constant_ = 1.0;
};

template <typename InputType>
static GetTestModelFn BuildUDOTestCase(const std::string& op_type,
                                       const TestInputDef<InputType>& input_def,
                                       const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                       const std::string& op_domain) {
  return [op_type, input_def, attrs, op_domain](ModelTestBuilder& builder) {
    auto* opset = builder.model_.add_opset_import();
    opset->set_domain(op_domain);
    opset->set_version(1);
    MakeTestInput<float>(builder, "input", input_def);
    builder.AddNode(
        op_type,
        op_type,
        {"input"},
        {"output"},
        op_domain,
        attrs);
    // Declare the output type and shape explicitly so ORT's type-inference pass can
    // resolve the output type without a custom shape-inference function on the placeholder op.
    // Real ONNX models exported by conversion tools carry this information in the graph's
    // output value_info; this mirrors that behavior.
    builder.MakeOutput<float>("output", input_def.GetShape());
  };
}

// Builds a QDQ model. The quantization parameters are computed from the provided input definition.
template <typename InputQType>
static GetTestQDQModelFn<InputQType> BuildUDOQDQTestCase(const std::string& op_type,
                                                         const TestInputDef<float>& input_def,
                                                         const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                         const std::string& op_domain) {
  return [op_type, input_def, attrs, op_domain](ModelTestBuilder& builder,
                                                std::vector<QuantParams<InputQType>>& output_qparams) {
    auto* opset = builder.model_.add_opset_import();
    opset->set_domain(op_domain);
    opset->set_version(1);
    MakeTestInput<float>(builder, "input", input_def);
    QuantParams<InputQType> input_qparams = GetTestInputQuantParams<InputQType>(input_def);
    std::string input_qdq = AddQDQNodePair<InputQType>(builder, "input_qdq", "input", input_qparams.scale, input_qparams.zero_point);
    builder.AddNode(
        op_type,
        op_type,
        {input_qdq},
        {"output"},
        op_domain,
        attrs);
    // The automatic domain uses an untyped variadic placeholder. Exporters provide
    // value_info for custom-op outputs; retain it for model type and shape inference.
    auto* value_info = builder.model_.mutable_graph()->add_value_info();
    value_info->set_name("output");
    auto* tensor_type = value_info->mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    for (const auto dim : input_def.GetShape()) tensor_type->mutable_shape()->add_dim()->set_dim_value(dim);
    AddQDQNodePairWithOutputAsGraphOutput<InputQType>(builder, "output_qdq", "output", output_qparams[0].scale,
                                                      output_qparams[0].zero_point);
  };
}

// Runs a QDQ model on the QNN HTP backend and compares output to CPU EP.
static void RunOpTestOnHTP(const std::string& op_type,
                           const TestInputDef<float>& input_def,
                           const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                           const ProviderOptions& provider_options,
                           int opset_version,
                           ExpectedEPNodeAssignment expected_ep_assignment) {
  Ort::CustomOpDomain v2_domain{kUdoDomain.data()};
  std::unique_ptr<Ort::Custom::OrtLiteCustomOp> my_add_op_ptr{Ort::Custom::CreateLiteCustomOp<MyAdd>("MyAdd", "CPUExecutionProvider")};
  v2_domain.Add(my_add_op_ptr.get());

  TestQDQModelAccuracy<uint8_t>(BuildUDOTestCase<float>(op_type, input_def, attrs, std::string(kUdoDomain)),       // f32_model_fn
                                BuildUDOQDQTestCase<uint8_t>(op_type, input_def, attrs, std::string(kUdoDomain)),  // qdq_model_fn
                                provider_options,
                                opset_version,
                                expected_ep_assignment,
                                QDQTolerance(),
                                OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                /*qnn_ctx_model_path=*/"",
                                /*session_option_pairs=*/{},
                                /*graph_optimization_level=*/std::nullopt,
                                /*qnn_ep_graph_checker=*/nullptr,
                                /*custom_op_domain=*/&v2_domain);
}

// Lookup is independent of the process working directory and the build toolchain.
static std::filesystem::path ExecutableDirectory() {
#ifdef _WIN32
  std::wstring path(32768, L'\0');
  const auto count = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  if (count == 0 || count == path.size()) throw std::runtime_error("Cannot locate test executable");
  path.resize(count);
  return std::filesystem::path(path).parent_path();
#else
  return std::filesystem::canonical("/proc/self/exe").parent_path();
#endif
}

struct UdoArtifact {
  std::filesystem::path path;
  std::filesystem::path dsp;
  std::string searched;
};

static UdoArtifact FindUdoArtifact(const std::filesystem::path& executable_dir,
                                   const std::string& override_dir, uint32_t htp_arch = 0) {
  std::vector<std::filesystem::path> dirs;
  if (!override_dir.empty()) dirs.emplace_back(override_dir);
  dirs.push_back(executable_dir / "custom_op/op_packages/htp");
  UdoArtifact result;
  for (const auto& dir : dirs) {
    const auto host = dir / "libQnnMyAddOpPackage.so";
    result.searched += host.string() + "\n";
    std::filesystem::path dsp;
    if (htp_arch != 0) {
      dsp = dir / ("hexagon-v" + std::to_string(htp_arch)) / "libQnnMyAddOpPackage.so";
      result.searched += dsp.string() + "\n";
    }
    if (std::filesystem::is_regular_file(host) && (dsp.empty() || std::filesystem::is_regular_file(dsp))) {
      result.path = std::filesystem::absolute(host);
      if (!dsp.empty()) result.dsp = std::filesystem::absolute(dsp);
      return result;
    }
  }
  return result;
}

class QnnHTPUdoTests : public QnnHTPBackendTests {
 protected:
  void SetUp() override {
    QnnHTPBackendTests::SetUp();
    if (HasFatalFailure() || IsSkipped()) return;
#ifdef BUILD_QNN_UDO_TEST
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
    uint32_t htp_arch = 0;
#ifdef __ANDROID__
    htp_arch = GetPlatformAttributes().htp_arch;
#endif
    const auto artifact = FindUdoArtifact(ExecutableDirectory(),
                                          ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_OP_PACKAGE_DIR", ""), htp_arch);
    ASSERT_FALSE(artifact.path.empty()) << "Required HTP Custom Op package pair missing. Searched:\n"
                                        << artifact.searched;
    package_path_ = artifact.path;
    dsp_path_ = artifact.dsp;
#else
    // Follow the repository skip pattern for MSVC warning compatibility.
    if (::testing::internal::AlwaysTrue()) {
      GTEST_SKIP() << "No HTP Custom Op host package is built for this target";
    }
#endif
  }

  const std::filesystem::path& package_path() const { return package_path_; }
  const std::filesystem::path& dsp_path() const { return dsp_path_; }

 private:
  std::filesystem::path package_path_;
  std::filesystem::path dsp_path_;
};

class QnnHTPUdoConfigurationErrorTests : public QnnHTPBackendTests {
 protected:
  void SetUp() override {
    QnnHTPBackendTests::SetUp();
    if (HasFatalFailure() || IsSkipped()) return;
#if !((defined(__linux__) && defined(__x86_64__)) || (defined(__ANDROID__) && defined(__aarch64__)))
    if (::testing::internal::AlwaysTrue()) GTEST_SKIP() << "Custom Op configuration error tests are not validated on this platform";
#endif
  }
};

static ProviderOptions UdoProviderOptions(const std::filesystem::path& host, const std::filesystem::path& dsp = {},
                                          const std::string& op_type = "MyAdd") {
  std::string packages = op_type + ":" + host.string() + ":MyAddOpPackageInterfaceProvider:CPU";
  if (!dsp.empty()) packages += "," + op_type + ":" + dsp.string() + ":MyAddOpPackageInterfaceProvider:HTP";
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"op_packages", packages}};
}

static void MakeUdoModel(ModelTestBuilder& builder, bool mixed = false) {
  const TestInputDef<float> input({1, 32}, false, -1.0f, 1.0f);
  std::vector<QuantParams<uint8_t>> output_qparams{{kOutputQuantScale, 0}};
  BuildUDOQDQTestCase<uint8_t>("MyAdd", input, {MakeAttribute("constant", kMyAddConstant)},
                               std::string(kUdoDomain))(builder, output_qparams);
  if (mixed) {
    // QNN does not support double tensors; this branch must stay on the CPU EP.
    builder.AddNode("double_cast", "Cast", {"output_qdq_dq_out"}, {"double_output"}, "",
                    {MakeAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE))});
    builder.MakeOutput<double>("double_output", std::vector<int64_t>{1, 32});
  }
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", 11}, {kMSDomain, 1}}) {
    auto* opset = builder.model_.add_opset_import();
    opset->set_domain(domain);
    opset->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
}

static void RunUdoWithoutCpuReference(ModelTestBuilder& builder, const ProviderOptions& options,
                                      ExpectedEPNodeAssignment assignment = ExpectedEPNodeAssignment::All,
                                      const std::unordered_map<std::string, std::string>& configs = {},
                                      const std::filesystem::path& model_path = {}) {
  const auto& input = builder.feeds_.at("input");
  const auto count = input.GetTensorTypeAndShapeInfo().GetElementCount();
  std::vector<float> expected(count);
  for (size_t i = 0; i < count; ++i) expected[i] = input.GetTensorData<float>()[i] + kMyAddConstant;
  const auto shape = input.GetTensorTypeAndShapeInfo().GetShape();
  auto provider_options = options;
  TryEnableQNNSaver(provider_options);
  auto session_configs = configs;
  std::string model_data = builder.model_.SerializeAsString();
  if (!model_path.empty()) {
    ONNX_NAMESPACE::ModelProto context;
    std::ifstream stream(model_path, std::ios::binary);
    ASSERT_TRUE(context.ParseFromIstream(&stream));
    model_data = context.SerializeAsString();
    // InferenceModel loads from bytes; this supplies the base for external binaries.
    session_configs[kOrtSessionOptionEpContextFilePath] = model_path.string();
  }
  std::vector<Ort::Value> outputs;
  std::vector<std::string> output_names;
  std::function<void(const Ort::Session&)> capture_output_names = [&output_names](const Ort::Session& session) {
    output_names = session.GetOutputNames();
  };
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model_data, "UDONoCpuReference", provider_options, assignment,
                                         builder.feeds_, outputs, ORT_LOGGING_LEVEL_ERROR, session_configs, std::nullopt, &capture_output_names));
  ASSERT_EQ(outputs.size(), builder.model_.graph().output_size());
  for (int output_index = 0; output_index < builder.model_.graph().output_size(); ++output_index) {
    const auto& output_name = output_names.at(output_index);
    const auto& output = outputs[output_index];
    ASSERT_EQ(output.GetTensorTypeAndShapeInfo().GetShape(), shape);
    ASSERT_EQ(output.GetTensorTypeAndShapeInfo().GetElementCount(), count);
    if ((output_name == "output_qdq_dq_out" || output_name == "output")) {
      ASSERT_EQ(output.GetTensorTypeAndShapeInfo().GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      for (size_t i = 0; i < count; ++i) EXPECT_NEAR(output.GetTensorData<float>()[i], expected[i], kOutputTolerance);
    } else if (output_name == "double_output") {
      ASSERT_EQ(output.GetTensorTypeAndShapeInfo().GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE);
      for (size_t i = 0; i < count; ++i) EXPECT_NEAR(output.GetTensorData<double>()[i], expected[i], kOutputTolerance);
    } else {
      FAIL() << "Unexpected Custom Op output: " << output_name;
    }
  }
}

TEST_F(QnnHTPUdoTests, UDO_Op_MyAdd) {
  RunOpTestOnHTP("MyAdd", TestInputDef<float>({1, 32}, false, -1.0f, 1.0f),
                 {MakeAttribute("constant", kMyAddConstant)},
                 UdoProviderOptions(package_path(), dsp_path()), 11, ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPUdoTests, UDO_Op_MyAdd_OverridesOnnxAddQdqGroup) {
  ScopedUdoDomain env(nullptr);
  ModelTestBuilder builder;
  const TestInputDef<float> input({1, 32}, false, 0.0f, 1.0f);
  for (const std::string name : {"lhs", "rhs"}) {
    MakeTestInput<float>(builder, name, input);
    AddQDQNodePair<uint8_t>(builder, name + "_qdq", name, 1.0f / 255.0f, 0);
  }
  builder.AddNode("custom_add", "Add", {"lhs_qdq_dq_out", "rhs_qdq_dq_out"}, {"sum"});
  AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "sum_qdq", "sum", 2.0f / 255.0f, 0);
  auto* opset = builder.model_.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  QnnScopedTempDir graph_directory;
  auto options = UdoProviderOptions(package_path(), dsp_path(), "Add");
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = graph_directory.path().string();
  constexpr std::string_view custom_candidate = "UDO node 'custom_add', package 'MyAddOpPackage'";
  QnnTestLogCapture custom_diagnostics;
  Ort::SessionOptions session_options;
  session_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_INFO);
  AttachQnnTestLogCapture(session_options, custom_diagnostics);
  session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisteredEpDeviceUniquePtr registered_ep;
  ASSERT_NO_FATAL_FAILURE(RegisterQnnEpLibrary(registered_ep, session_options, "QNNExecutionProvider", options));
  const auto model_data = builder.model_.SerializeAsString();
  Ort::Session session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options);
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(session, "QNNExecutionProvider", ExpectedEPNodeAssignment::All));
  size_t add_count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(graph_directory.path())) {
    if (entry.path().extension() != ".json" ||
        entry.path().stem().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    ASSERT_TRUE(stream.good());
    const auto graph = nlohmann::json::parse(stream);
    for (const auto& node : graph.at("graph").at("nodes")) {
      if (node.at("type") == "Add") {
        EXPECT_EQ(node.at("package"), "MyAddOpPackage");
        ++add_count;
      }
    }
  }
  EXPECT_EQ(add_count, 1u);
  EXPECT_GT(custom_diagnostics.CountContaining(std::string(custom_candidate) + ", mode Grouped accepted."), 0u);

  std::vector<Ort::Value> outputs;
  Ort::RunOptions run_options;
  ASSERT_NO_FATAL_FAILURE(RunWithEP(session, run_options, builder.feeds_, outputs));
  ASSERT_EQ(outputs.size(), 1u);
  const auto count = builder.feeds_.at("lhs").GetTensorTypeAndShapeInfo().GetElementCount();
  const auto* lhs = builder.feeds_.at("lhs").GetTensorData<float>();
  const auto* rhs = builder.feeds_.at("rhs").GetTensorData<float>();
  ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetElementCount(), count);
  const auto* actual = outputs[0].GetTensorData<float>();
  for (size_t i = 0; i < count; ++i) {
    EXPECT_NEAR(actual[i], lhs[i] + rhs[i], 3.0f * 2.0f / 255.0f);
  }

  // Keep the first session and EP library alive so unloading cannot hide a global mapping.
  QnnTestLogCapture diagnostics;
  Ort::SessionOptions native_options;
  native_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
  native_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  native_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_VERBOSE);
  AttachQnnTestLogCapture(native_options, diagnostics);
  options.erase("op_packages");
  options.erase("dump_json_qnn_graph");
  options.erase("json_qnn_graph_dir");
  native_options.AppendExecutionProvider_V2(*GetOrtEnv(), {Ort::ConstEpDevice(registered_ep.get())}, options);
  Ort::Session native_session(*GetOrtEnv(), model_data.data(), model_data.size(), native_options);
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(native_session, "QNNExecutionProvider", ExpectedEPNodeAssignment::All));
  EXPECT_EQ(diagnostics.CountContaining(custom_candidate), 0u);
}

TEST_F(QnnHTPUdoTests, UDO_Op_MyAdd_AutoDomainOnly) {
  ScopedUdoDomain env("udo_domain:MyAdd");
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  RunUdoWithoutCpuReference(builder, UdoProviderOptions(package_path(), dsp_path()));
}

TEST_F(QnnHTPUdoTests, UDO_Op_MyAdd_ManualPlusAutoDomain) {
  ScopedUdoDomain env("udo_domain:MyAdd");
  RunOpTestOnHTP("MyAdd", TestInputDef<float>({1, 32}, false, -1.0f, 1.0f),
                 {MakeAttribute("constant", kMyAddConstant)},
                 UdoProviderOptions(package_path(), dsp_path()), 11, ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPUdoConfigurationErrorTests, UDO_Op_MyAdd_InvalidOpPackagePath) {
  ScopedUdoDomain env("udo_domain:MyAdd");
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  const auto missing = ExecutableDirectory() / "nonexistent_custom_op.so";
  const ProviderOptions options{{"backend_type", "htp"},
                                {"op_packages", "MyAdd:" + missing.string() + ":MyAddOpPackageInterfaceProvider:CPU"}};
  QnnTestLogCapture diagnostics;
  Ort::SessionOptions session_options;
  AttachQnnTestLogCapture(session_options, diagnostics);
  session_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  RegisteredEpDeviceUniquePtr registered_ep;
  ASSERT_NO_FATAL_FAILURE(RegisterQnnEpLibrary(registered_ep, session_options, "UDOInvalidPath", options));
  const auto model_data = builder.model_.SerializeAsString();
  // ORT logs the EP registration error before reporting the unassigned MyAdd
  // node as the session exception. A session logger also works on Android,
  // where the default logger writes to logcat rather than stderr.
  EXPECT_THROW(Ort::Session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options), Ort::Exception);
  EXPECT_GT(diagnostics.CountContaining("Failed to register op package"), 0u);
  EXPECT_GT(diagnostics.CountContaining("Could not open op package path"), 0u);
  EXPECT_GT(diagnostics.CountContaining(missing.string()), 0u);
}

TEST_F(QnnHTPUdoConfigurationErrorTests, UDO_Op_MyAdd_CustomDomainEnvVarUnset) {
  ScopedUdoDomain env(nullptr);
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  std::vector<Ort::Value> outputs;
  try {
    InferenceModel(builder.model_.SerializeAsString(), "UDONoDomain", ProviderOptions{{"backend_type", "htp"}},
                   ExpectedEPNodeAssignment::All, builder.feeds_, outputs);
    FAIL() << "Model without a custom domain must fail to load";
  } catch (const Ort::Exception& error) {
    EXPECT_NE(std::string(error.what()).find("MyAdd"), std::string::npos);
  }
}

static void TestUdoContextRoundTrip(const std::filesystem::path& package, const std::filesystem::path& dsp, bool mixed) {
  QnnScopedTempDir temporary_directory;
  const auto& dir = temporary_directory.path();
  const auto context_path = dir / "myadd_ctx.onnx";
  ModelTestBuilder builder;
  MakeUdoModel(builder, mixed);
  const auto assignment = mixed ? ExpectedEPNodeAssignment::Some : ExpectedEPNodeAssignment::All;
  {
    ScopedUdoDomain env("udo_domain:MyAdd");
    ASSERT_NO_FATAL_FAILURE(RunUdoWithoutCpuReference(builder, UdoProviderOptions(package, dsp), assignment,
                                                      {{kOrtSessionOptionEpContextEnable, "1"}, {kOrtSessionOptionEpContextEmbedMode, "0"}, {kOrtSessionOptionEpContextFilePath, context_path.string()}}));
  }
  ONNX_NAMESPACE::ModelProto context;
  std::ifstream stream(context_path, std::ios::binary);
  ASSERT_TRUE(context.ParseFromIstream(&stream));
  bool has_context = false;
  bool has_cpu_cast = false;
  bool has_binary = false;
  for (const auto& node : context.graph().node()) {
    EXPECT_NE(node.op_type(), "MyAdd");
    has_context |= node.op_type() == "EPContext";
    has_cpu_cast |= node.op_type() == "Cast";
    if (node.op_type() == "EPContext") {
      for (const auto& attr : node.attribute()) {
        if (attr.name() == "ep_cache_context") {
          has_binary |= std::filesystem::is_regular_file(dir / attr.s());
        }
      }
    }
  }
  ASSERT_TRUE(has_context);
  ASSERT_TRUE(has_binary);
  EXPECT_EQ(has_cpu_cast, mixed);
  ScopedUdoDomain env(nullptr);
  RunUdoWithoutCpuReference(builder, UdoProviderOptions(package, dsp), assignment, {}, context_path);
}

TEST_F(QnnHTPUdoTests, UDO_Op_MyAdd_EPContext_GenAndLoad) {
  TestUdoContextRoundTrip(package_path(), dsp_path(), false);
}

TEST_F(QnnHTPUdoTests, UDO_Op_MyAdd_MixedEPContext) {
  TestUdoContextRoundTrip(package_path(), dsp_path(), true);
}

// These two entry points run in separate processes from the archive scripts.
// Ordinary unit-test runs retain the in-process round-trip coverage above.
static ProviderOptions WithUdoContextTarget(ProviderOptions options) {
  const auto target = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_CONTEXT_TARGET", "");
  std::istringstream fields(target);
  for (const auto* key : {"htp_arch", "soc_model", "vtcm_mb"}) {
    std::string value;
    if (!std::getline(fields, value, ':') || value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
      throw std::runtime_error("ORT_QNN_UDO_CONTEXT_TARGET must specify htp_arch:soc_model:vtcm_mb");
    }
    options[key] = value;
  }
  std::string extra;
  if (std::getline(fields, extra, ':')) throw std::runtime_error("Unexpected Custom Op target field");
  return options;
}

static ProviderOptions UdoContextOptions(const std::filesystem::path& host,
                                         const std::filesystem::path& dsp) {
  return WithUdoContextTarget(UdoProviderOptions(host, dsp));
}

static void CheckUdoContextArtifacts(const std::filesystem::path& path) {
  ONNX_NAMESPACE::ModelProto context;
  std::ifstream stream(path, std::ios::binary);
  ASSERT_TRUE(context.ParseFromIstream(&stream));
  bool found_context = false;
  bool found_binary = false;
  for (const auto& node : context.graph().node()) {
    ASSERT_EQ(node.op_type(), "EPContext");
    found_context = true;
    for (const auto& attr : node.attribute()) {
      if (attr.name() == "source") {
        EXPECT_EQ(attr.s(), "QNNExecutionProvider");
      }
      if (attr.name() == "ep_cache_context") {
        const auto binary = path.parent_path() / attr.s();
        ASSERT_TRUE(std::filesystem::is_regular_file(binary));
        ASSERT_GT(std::filesystem::file_size(binary), 0u);
        found_binary = true;
      }
    }
  }
  ASSERT_TRUE(found_context);
  ASSERT_TRUE(found_binary);
}

TEST_F(QnnHTPUdoTests, UDO_AOT_GenerateContext) {
  const auto directory = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_CONTEXT_DIR", "");
  if (directory.empty()) GTEST_SKIP() << "Run custom_op/run_custom_op_tests.sh";
  const std::filesystem::path path = std::filesystem::path(directory) / "myadd_ctx.onnx";
  std::filesystem::create_directories(path.parent_path());
  ScopedUdoDomain env("udo_domain:MyAdd");
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  const auto model = builder.model_.SerializeAsString();
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  session_options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
  session_options.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "0");
  session_options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, path.string().c_str());
  RegisteredEpDeviceUniquePtr registered_ep;
  ASSERT_NO_FATAL_FAILURE(RegisterQnnEpLibrary(registered_ep, session_options, "QNNExecutionProvider",
                                               UdoContextOptions(package_path(), dsp_path())));
  Ort::Session session(*GetOrtEnv(), model.data(), model.size(), session_options);
  ASSERT_NO_FATAL_FAILURE(CheckUdoContextArtifacts(path));
  std::ofstream source(path.parent_path() / "myadd_qdq.onnx", std::ios::binary);
  ASSERT_TRUE(builder.model_.SerializeToOstream(&source));
}

TEST_F(QnnHTPUdoTests, UDO_AOT_LoadContext) {
  const auto directory = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_CONTEXT_DIR", "");
  if (directory.empty()) GTEST_SKIP() << "Run custom_op/run_custom_op_tests.sh";
  const auto path = std::filesystem::path(directory) / "myadd_ctx.onnx";
  ASSERT_NO_FATAL_FAILURE(CheckUdoContextArtifacts(path));
  ScopedUdoDomain env(nullptr);
  auto options = UdoContextOptions(package_path(), dsp_path());
#ifdef __ANDROID__
  // A pure EPContext needs only the DSP execution half; no graph preparation.
  options["op_packages"] = "MyAdd:" + dsp_path().filename().string() + ":MyAddOpPackageInterfaceProvider:HTP";
#endif
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  RunUdoWithoutCpuReference(builder, options, ExpectedEPNodeAssignment::All,
                            {{kOrtSessionOptionsDisableCPUEPFallback, "1"}}, path);
}

TEST_F(QnnHTPBackendTests, UDO_AOT_QueryTarget) {
  const auto directory = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_CONTEXT_DIR", "");
  if (directory.empty()) GTEST_SKIP() << "Run custom_op/run_custom_op_tests.sh";
  const auto& attributes = GetPlatformAttributes();
  std::ofstream target(std::filesystem::path(directory) / "custom_op_device_target.txt");
  ASSERT_TRUE(target.is_open());
  target << attributes.htp_arch << ':' << attributes.soc_model << ':' << attributes.vtcm_size_mb << '\n';
  ASSERT_TRUE(target.good());
}

class QnnHTPUdoAotTests : public QnnHTPBackendTests {
 protected:
  void SetUp() override {
    QnnHTPBackendTests::SetUp();
    if (HasFatalFailure() || IsSkipped()) return;
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    const auto directory = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_CONTEXT_DIR", "");
    if (directory.empty()) GTEST_SKIP() << "Run custom_op/run_custom_op_tests.sh for Linux ARM64 AOT";
    context_path_ = std::filesystem::path(directory) / "myadd_ctx.onnx";
    ASSERT_NO_FATAL_FAILURE(CheckUdoContextArtifacts(context_path_));
    const auto options = WithUdoContextTarget({});
    const auto& attributes = GetPlatformAttributes();
    ASSERT_EQ(std::to_string(attributes.htp_arch), options.at("htp_arch"));
    ASSERT_EQ(std::to_string(attributes.soc_model), options.at("soc_model"));
    ASSERT_EQ(std::to_string(attributes.vtcm_size_mb), options.at("vtcm_mb"));
    const auto override_dir = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_OP_PACKAGE_DIR", "");
    std::vector<std::filesystem::path> directories;
    if (!override_dir.empty()) directories.emplace_back(override_dir);
    directories.push_back(ExecutableDirectory() / "custom_op/op_packages/htp");
    for (const auto& root : directories) {
      const auto skel = root / ("hexagon-v" + std::to_string(attributes.htp_arch)) / "libQnnMyAddOpPackage.so";
      if (std::filesystem::is_regular_file(skel)) return;
    }
    FAIL() << "Required Linux ARM64 Custom Op DSP package missing";
#else
    if (::testing::internal::AlwaysTrue()) GTEST_SKIP() << "This AOT-only fixture targets native Linux ARM64";
#endif
  }

  const std::filesystem::path& ContextPath() const { return context_path_; }

 private:
  std::filesystem::path context_path_;
};

TEST_F(QnnHTPUdoAotTests, UDO_AOT_LoadContext) {
  ScopedUdoDomain env(nullptr);
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  const auto options = WithUdoContextTarget({{"backend_type", "htp"},
                                             {"op_packages", "MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP"}});
  RunUdoWithoutCpuReference(builder, options, ExpectedEPNodeAssignment::All,
                            {{kOrtSessionOptionsDisableCPUEPFallback, "1"}}, ContextPath());
}

// Windows QNN may report Dynamic SDM instead of a concrete hardware SoC ID.
// Architecture/VTCM checks and successful HTP context loading remain mandatory.
static bool UdoWindowsSocMatches(uint32_t reported, const std::string& context_soc) {
  return reported == QNN_SOC_MODEL_DYNAMIC_SDM || std::to_string(reported) == context_soc;
}

TEST(QnnUdoWindowsTarget, UDO_AOT_SocModel) {
  EXPECT_TRUE(UdoWindowsSocMatches(60, "60"));
  EXPECT_TRUE(UdoWindowsSocMatches(88, "88"));
  EXPECT_TRUE(UdoWindowsSocMatches(QNN_SOC_MODEL_DYNAMIC_SDM, "60"));
  EXPECT_TRUE(UdoWindowsSocMatches(QNN_SOC_MODEL_DYNAMIC_SDM, "88"));
  EXPECT_FALSE(UdoWindowsSocMatches(87, "88"));
  EXPECT_FALSE(UdoWindowsSocMatches(60, "88"));
  EXPECT_FALSE(UdoWindowsSocMatches(QNN_SOC_MODEL_UNKNOWN, "88"));
}

// The Windows AOT workflow consumes a Linux-produced pure EPContext. It never loads the
// Linux host registration library or prepares a graph on Windows.
class QnnHTPUdoWindowsAotTests : public QnnHTPBackendTests {
 protected:
  void SetUp() override {
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__)) && !defined(_M_ARM64EC)
    directory_ = ParseEnvironmentVariableWithDefault<std::string>("ORT_QNN_UDO_CONTEXT_DIR", "");
    if (directory_.empty()) GTEST_SKIP() << "Run custom_op/run_custom_op_tests.ps1 for the opt-in Windows AOT workflow";
    QnnHTPBackendTests::SetUp();
    if (HasFatalFailure() || IsSkipped()) return;
    const auto options = Options("libQnnMyAddOpPackage.so");
    const auto& attributes = GetPlatformAttributes();
    ASSERT_TRUE(attributes.htp_arch == 73 || attributes.htp_arch == 81)
        << "The Windows AOT workflow targets HTP V73 and V81";
    ASSERT_EQ(std::to_string(attributes.htp_arch), options.at("htp_arch"));
    ASSERT_TRUE(UdoWindowsSocMatches(attributes.soc_model, options.at("soc_model")))
        << "Reported SoC " << attributes.soc_model << " differs from context SoC " << options.at("soc_model");
    ASSERT_EQ(std::to_string(attributes.vtcm_size_mb), options.at("vtcm_mb"));
    ASSERT_NO_FATAL_FAILURE(CheckUdoContextArtifacts(ContextPath()));
    ASSERT_TRUE(std::filesystem::is_regular_file(ExecutableDirectory() / "libQnnMyAddOpPackage.so"));
#else
    if (::testing::internal::AlwaysTrue()) {
      GTEST_SKIP() << "The Windows AOT workflow requires native Windows ARM64; x64 and ARM64EC/X are unsupported";
    }
#endif
  }

  std::filesystem::path ContextPath() const { return directory_ / "myadd_ctx.onnx"; }
  static ProviderOptions Options(const std::string& skel) {
    return WithUdoContextTarget({{"backend_type", "htp"},
                                 {"offload_graph_io_quantization", "0"},
                                 {"op_packages", "MyAdd:" + skel + ":MyAddOpPackageInterfaceProvider:HTP"}});
  }

 private:
  std::filesystem::path directory_;
};

TEST_F(QnnHTPUdoWindowsAotTests, UDO_AOT_LoadContext) {
  ScopedUdoDomain env(nullptr);
  ModelTestBuilder builder;
  MakeUdoModel(builder);
  RunUdoWithoutCpuReference(builder, Options("libQnnMyAddOpPackage.so"), ExpectedEPNodeAssignment::All,
                            {{kOrtSessionOptionsDisableCPUEPFallback, "1"}}, ContextPath());
}

TEST_F(QnnHTPUdoWindowsAotTests, UDO_AOT_InvalidSkelPath) {
  ScopedUdoDomain env(nullptr);
  const auto missing = "nonexistent_custom_op.so";
  ASSERT_FALSE(std::filesystem::exists(ExecutableDirectory() / missing));
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr registered_ep;
  ASSERT_NO_FATAL_FAILURE(RegisterQnnEpLibrary(registered_ep, session_options, "QNNExecutionProvider", Options(missing)));
  // The invalid package must prevent session creation, rather than silently
  // using a CPU fallback or crashing the process.
  try {
    Ort::Session session(*GetOrtEnv(), ContextPath().c_str(), session_options);
    FAIL() << "A missing Custom Op DSP package must prevent context loading";
  } catch (const Ort::Exception& error) {
    EXPECT_NE(std::string(error.what()), "");
    std::cout << "Expected missing Custom Op DSP package error: " << error.what() << '\n';
  }
}

TEST(QnnUdoArtifactLookup, UDO_Op_MyAdd_ArtifactLookup) {
  constexpr uint32_t lookup_arch = 81;
  EXPECT_TRUE(std::filesystem::is_directory(ExecutableDirectory()));
  QnnScopedTempDir temporary_directory;
  const auto& missing = temporary_directory.path();
  const auto override_dir = missing / "override";
  const auto packaged_dir = missing / "custom_op/op_packages/htp";
  const auto artifact = FindUdoArtifact(missing, override_dir.string(), lookup_arch);
  EXPECT_TRUE(artifact.path.empty());
  EXPECT_NE(artifact.searched.find("override"), std::string::npos);
  EXPECT_NE(artifact.searched.find("custom_op/op_packages/htp"), std::string::npos);
  std::filesystem::create_directories(override_dir);
  std::filesystem::create_directories(packaged_dir);
  const auto name = "libQnnMyAddOpPackage.so";
  for (const auto& root : {override_dir, packaged_dir}) {
    const auto dir = root / ("hexagon-v" + std::to_string(lookup_arch));
    std::filesystem::create_directories(dir);
    std::ofstream file(dir / name);
  }
  {
    std::ofstream file(missing / name);
  }
  EXPECT_TRUE(FindUdoArtifact(missing, override_dir.string(), lookup_arch).path.empty());
  {
    std::ofstream file(packaged_dir / name);
  }
  EXPECT_EQ(FindUdoArtifact(missing, override_dir.string(), lookup_arch).path, packaged_dir / name);
  {
    std::ofstream file(override_dir / name);
  }
  EXPECT_EQ(FindUdoArtifact(missing, override_dir.string(), lookup_arch).path, override_dir / name);
  const auto dsp_dir = "hexagon-v" + std::to_string(lookup_arch);
  EXPECT_EQ(FindUdoArtifact(missing, override_dir.string(), lookup_arch).dsp, override_dir / dsp_dir / name);
  std::filesystem::remove(override_dir / dsp_dir / name);
  // An incomplete override must never be paired with another root's DSP half.
  const auto fallback = FindUdoArtifact(missing, override_dir.string(), lookup_arch);
  EXPECT_EQ(fallback.path, packaged_dir / name);
  EXPECT_EQ(fallback.dsp, packaged_dir / dsp_dir / name);
  std::filesystem::remove(packaged_dir / dsp_dir / name);
  EXPECT_TRUE(FindUdoArtifact(missing, override_dir.string(), lookup_arch).path.empty());
}

}  // namespace test
}  // namespace onnxruntime

#endif
