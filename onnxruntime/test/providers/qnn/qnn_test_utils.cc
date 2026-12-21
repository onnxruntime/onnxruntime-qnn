// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "onnxruntime_c_api.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"
#include "test/unittest_util/model_test_builder.h"
#if !defined(ORT_MINIMAL_BUILD)

#include "test/providers/qnn/qnn_test_utils.h"

#include <cstdlib>

// QnnHtpDevice.h and QnnGpuDevice.h both define struct _QnnDevice_DeviceInfoExtension_t, so they cannot be
// included in the same translation unit. Rename the GPU header's tag while including it.
#define _QnnDevice_DeviceInfoExtension_t _QnnGpuDevice_DeviceInfoExtension_t
#include "GPU/QnnGpuDevice.h"
#undef _QnnDevice_DeviceInfoExtension_t
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>
#include "test/util/include/api_asserts.h"
#include "test/util/include/asserts.h"
#include "test/util/include/test/test_environment.h"

#include "test/util/env_var_utils.h"

// Platform-specific includes for dynamic library loading
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace onnxruntime {
namespace test {

// Self-contained dynamic library loading functions to avoid using internal ORT APIs
namespace {

#if defined(_WIN32)
// Windows implementation using Win32 API
void* LoadDynamicLibraryImpl(const std::string& library_path) {
  return static_cast<void*>(LoadLibraryA(library_path.c_str()));
}

void* GetSymbolFromLibraryImpl(void* library_handle, const std::string& symbol_name) {
  if (!library_handle) return nullptr;
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library_handle), symbol_name.c_str()));
}

void UnloadDynamicLibraryImpl(void* library_handle) {
  if (library_handle) {
    FreeLibrary(static_cast<HMODULE>(library_handle));
  }
}

#else
// Linux implementation using dlopen/dlsym/dlclose
void* LoadDynamicLibraryImpl(const std::string& library_path) {
  return dlopen(library_path.c_str(), RTLD_LAZY);
}

void* GetSymbolFromLibraryImpl(void* library_handle, const std::string& symbol_name) {
  if (!library_handle) return nullptr;
  return dlsym(library_handle, symbol_name.c_str());
}

void UnloadDynamicLibraryImpl(void* library_handle) {
  if (library_handle) {
    dlclose(library_handle);
  }
}
#endif

}  // anonymous namespace

std::vector<float> GetFloatDataInRange(float min_val, float max_val, size_t num_elems) {
  if (num_elems == 0) {
    return {};
  }

  if (num_elems == 1) {
    return {min_val};
  }

  std::vector<float> data;
  data.reserve(num_elems);

  const float step_size = (max_val - min_val) / static_cast<float>(num_elems - 1);
  float val = min_val;
  for (size_t i = 0; i < num_elems; i++) {
    data.push_back(val);
    val += step_size;
  }

  // Ensure that max_val is included exactly (due to rounding from adding step sizes).
  data[num_elems - 1] = max_val;

  return data;
}

std::vector<float> GetSequentialFloatData(const std::vector<int64_t>& shape, float start, float step) {
  if (shape.empty()) {
    return {};
  }

  int64_t count = 1;
  for (auto dim : shape) {
    count *= dim;
  }

  std::vector<float> data;
  data.reserve(static_cast<size_t>(count));

  float val = start;
  for (int64_t i = 0; i < count; i++) {
    data.push_back(val);
    val += step;
  }

  return data;
}

TestInputDef<Ort::Float16_t> ConvertToFP16InputDef(const TestInputDef<float>& input_def) {
  if (input_def.IsRawData()) {
    std::vector<Ort::Float16_t> input_data_fp16;
    input_data_fp16.reserve(input_def.GetRawData().size());
    for (float f32_val : input_def.GetRawData()) {
      input_data_fp16.push_back(Ort::Float16_t(f32_val));
    }

    return TestInputDef<Ort::Float16_t>(input_def.GetShape(), input_def.IsInitializer(), input_data_fp16);
  } else {
    auto rand_data = input_def.GetRandomDataInfo();
    return TestInputDef<Ort::Float16_t>(input_def.GetShape(), input_def.IsInitializer(),
                                        Ort::Float16_t(rand_data.min), Ort::Float16_t(rand_data.max));
  }
}

// Mirrors SafeIntExceptionHandler in core/providers/qnn/common/qnn_safeint.h.
// Defined here because that header cannot be included in test builds:
// ORT's core/common/safeint.h declares SafeIntExceptionHandler as a class
// template, which conflicts with qnn_safeint.h's concrete class definition.
class SafeIntExceptionHandler : public std::exception {
 public:
  [[noreturn]] static void SafeIntOnOverflow() {
    throw std::runtime_error("Integer overflow");
  }

  [[noreturn]] static void SafeIntOnDivZero() {
    throw std::runtime_error("Divide by zero");
  }
};

size_t SizeHelper(std::vector<int64_t> shape, size_t start, size_t end) {
  // Must return 1 for an empty sequence
  int64_t size = 1;
  for (size_t i = start; i < end; i++) {
    if (shape[i] < 0) return static_cast<size_t>(-1);
    if (shape[i] != 0 && size > std::numeric_limits<int64_t>::max() / shape[i]) {
      return static_cast<size_t>(-1);
    }
    size *= shape[i];
  }
  return static_cast<size_t>(size);
}

size_t SizeToDimension(std::vector<int64_t> shape, size_t dimension) {
  QNN_ASSERT(dimension <= shape.size());

  int64_t size = SizeHelper(shape, 0, dimension);
  return size;
}

size_t SizeFromDimension(std::vector<int64_t> shape, size_t dimension) {
  const size_t num_dims = shape.size();
  QNN_ASSERT(dimension <= num_dims);

  int64_t size = SizeHelper(shape, dimension, num_dims);
  return size;
}

size_t SizeOfShape(std::vector<int64_t> shape) {
  return SizeHelper(shape, 0, shape.size());
}

void TryEnableQNNSaver(ProviderOptions& qnn_options) {
  // Allow dumping QNN API calls to file by setting an environment variable that enables the QNN Saver backend.
  constexpr auto kEnableQNNSaverEnvironmentVariableName = "ORT_UNIT_TEST_ENABLE_QNN_SAVER";
  static std::optional<int> enable_qnn_saver = ParseEnvironmentVariable<int>(kEnableQNNSaverEnvironmentVariableName);

  if (enable_qnn_saver.has_value() && *enable_qnn_saver != 0) {
#if defined(_WIN32)
    qnn_options["qnn_saver_path"] = "QnnSaver.dll";
#else
    qnn_options["qnn_saver_path"] = "libQnnSaver.so";
#endif  // defined(_WIN32)
  }
}

void RegisterQnnEpLibrary(RegisteredEpDeviceUniquePtr& registered_ep_device,
                          Ort::SessionOptions& session_options,
                          const std::string& registration_name,
                          const std::unordered_map<std::string, std::string>& ep_options,
                          bool simulated) {
  Ort::Env* ort_env = GetOrtEnv();
  const OrtApi& c_api = Ort::GetApi();

  std::filesystem::path library_path = "";
  if (simulated) {
    library_path =
#if _WIN32
        "onnxruntime_providers_qnn_simulation.dll";
#else
        "libonnxruntime_providers_qnn_simulation.so";
#endif
  } else {
    library_path =
#if _WIN32
        "onnxruntime_providers_qnn.dll";
#else
        "libonnxruntime_providers_qnn.so";
#endif
  }

  ASSERT_ORTSTATUS_OK(c_api.RegisterExecutionProviderLibrary(*ort_env,
                                                             registration_name.c_str(),
                                                             library_path.c_str()));

  const OrtEpDevice* const* ep_devices = nullptr;
  size_t num_devices;
  ASSERT_ORTSTATUS_OK(c_api.GetEpDevices(*ort_env, &ep_devices, &num_devices));

  auto target_hw_device_type = OrtHardwareDeviceType_CPU;
  if ((ep_options.find("backend_type") != ep_options.end() && ep_options.at("backend_type") == "htp") ||
      (ep_options.find("backend_path") != ep_options.end() && ep_options.at("backend_path") ==
#if _WIN32
                                                                  "QnnHtp.dll"
#else
                                                                  "libQnnHtp.so"
#endif
       )) {
    target_hw_device_type = OrtHardwareDeviceType_NPU;
  } else if ((ep_options.find("backend_type") != ep_options.end() && ep_options.at("backend_type") == "gpu") ||
             (ep_options.find("backend_path") != ep_options.end() && ep_options.at("backend_path") ==
#if _WIN32
                                                                         "QnnGpu.dll"
#else
                                                                         "libQnnGpu.so"
#endif
              )) {
#if defined(__linux__)
    target_hw_device_type = OrtHardwareDeviceType_CPU;
#else
    target_hw_device_type = OrtHardwareDeviceType_GPU;
#endif
  }

  auto it = std::find_if(ep_devices, ep_devices + num_devices,
                         [&c_api, &registration_name, &target_hw_device_type](const OrtEpDevice* ep_device) {
                           return (c_api.EpDevice_EpName(ep_device) == registration_name &&
                                   c_api.HardwareDevice_Type(c_api.EpDevice_Device(ep_device)) == target_hw_device_type);
                         });

  if (it == ep_devices + num_devices) {
    OrtStatus* unregister_status = c_api.UnregisterExecutionProviderLibrary(*ort_env, registration_name.c_str());
    if (unregister_status != nullptr) {
      c_api.ReleaseStatus(unregister_status);
    }
    FAIL() << "No " << target_hw_device_type << " device was advertised by " << registration_name;
    return;
  }

  registered_ep_device = RegisteredEpDeviceUniquePtr(*it, [registration_name](const OrtEpDevice* /*ep*/) {
    OrtStatus* status = Ort::GetApi().UnregisterExecutionProviderLibrary(*GetOrtEnv(), registration_name.c_str());
    if (status != nullptr) {
      Ort::GetApi().ReleaseStatus(status);
    }
  });

  session_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(registered_ep_device.get())}, ep_options);
}

void RunQnnModelTest(const GetTestModelFn& build_test_case, ProviderOptions provider_options,
                     int opset_version, const EPVerificationParams& verification_params,
                     OrtLoggingLevel log_severity,
                     bool verify_outputs, Ort::CustomOpDomain* custom_op_domain) {
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  std::filesystem::path output_dir;
  if (QNNTestEnvironment::GetInstance().dump_onnx() ||
      QNNTestEnvironment::GetInstance().dump_json() ||
      QNNTestEnvironment::GetInstance().dump_dlc()) {
    output_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  }

  // Add kMSDomain to cover contrib op like Gelu
  const std::unordered_map<std::string, int> domain_to_version = {{"", opset_version}, {kMSDomain, 1}};

  ModelTestBuilder helper;
  build_test_case(helper);
  for (const auto& [domain, version] : domain_to_version) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  // Serialize the model to a string.
  std::string model_data;
  helper.model_.SerializeToString(&model_data);

  if (QNNTestEnvironment::GetInstance().dump_onnx()) {
    // TODO: Use public logger
    // LOGS(logging_manager.DefaultLogger(), VERBOSE) << "Save onnx model at: " << dump_path;
    auto dump_path = output_dir / "dumped_f32_model.onnx";
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(model_data.data(), static_cast<std::streamsize>(model_data.size()));
  }

  if (QNNTestEnvironment::GetInstance().dump_dlc()) {
    provider_options["dump_qnn_ir_dlc"] = "1";
    provider_options["dump_qnn_ir_dlc_dir"] = output_dir.string();
#if defined(_WIN32)
    provider_options["qnn_ir_backend_path"] = "QnnIr.dll";
#else
    provider_options["qnn_ir_backend_path"] = "libQnnIr.so";
#endif  // defined(_WIN32)
  }
  if (QNNTestEnvironment::GetInstance().dump_json()) {
    provider_options["dump_json_qnn_graph"] = "1";
    provider_options["json_qnn_graph_dir"] = output_dir.string();
  }

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  // By default, 8 is used, which will impact time to run all
  // unit tests due to overhead of thread creation/destruction
  provider_options["num_graph_prepare_threads"] = "1";
#endif

  // Run with QNN.
  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string& registration_name = "QNNExecutionProvider";
  Ort::SessionOptions session_options;
  if (custom_op_domain != nullptr) {
    session_options.Add(*custom_op_domain);
  }

  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  session_options.SetLogSeverityLevel(log_severity);
  if (QNNTestEnvironment::GetInstance().verbose()) {
    session_options.SetLogSeverityLevel(OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE);
  }

  TryEnableQNNSaver(provider_options);
  RegisterQnnEpLibrary(registered_ep_device, session_options, registration_name, provider_options);
  RunAndVerifyOutputsWithEP(AsByteSpan(model_data.data(), model_data.size()),
                            session_options,
                            registration_name,
                            "QNN_EP_TestLogID",
                            helper.feeds_,
                            verification_params,
                            verify_outputs,
                            custom_op_domain);
}

void InferenceModelCPU(const std::string& model_data,
                       const char* log_id,
                       std::unordered_map<std::string, Ort::Value>& feeds,
                       std::vector<Ort::Value>& output_vals,
                       std::optional<GraphOptimizationLevel> graph_optimization_level,
                       Ort::CustomOpDomain* custom_op_domain) {
  Ort::SessionOptions session_options;
  if (custom_op_domain != nullptr) {
    session_options.Add(*custom_op_domain);
  }
  session_options.SetLogId(log_id);

  if (graph_optimization_level.has_value()) {
    session_options.SetGraphOptimizationLevel(graph_optimization_level.value());
  }

  Ort::Session session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options);

  // Prepare inputs using public API
  std::vector<std::string> ort_input_names = session.GetInputNames();
  std::vector<std::string> ort_output_names = session.GetOutputNames();
  size_t input_count = ort_input_names.size();
  size_t output_count = ort_output_names.size();
  std::vector<const char*> ort_input_names_cstr(input_count);
  std::vector<const char*> ort_output_names_cstr(output_count);
  std::transform(ort_input_names.begin(), ort_input_names.end(), ort_input_names_cstr.begin(),
                 [](const std::string& s) { return s.c_str(); });
  std::transform(ort_output_names.begin(), ort_output_names.end(), ort_output_names_cstr.begin(),
                 [](const std::string& s) { return s.c_str(); });

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.reserve(input_count);
  for (size_t i = 0; i < input_count; ++i) {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    ort_inputs.emplace_back(Ort::Value::CreateTensor(
        memory_info,
        (void*)feeds.at(ort_input_names[i]).GetTensorRawData(),
        feeds.at(ort_input_names[i]).GetTensorSizeInBytes(),
        feeds.at(ort_input_names[i]).GetTypeInfo().GetTensorTypeAndShapeInfo().GetShape().data(),
        feeds.at(ort_input_names[i]).GetTypeInfo().GetTensorTypeAndShapeInfo().GetShape().size(),
        feeds.at(ort_input_names[i]).GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType()));
  }

  // Run inference
  output_vals = session.Run(
      Ort::RunOptions{nullptr},
      ort_input_names_cstr.data(),
      ort_inputs.data(),
      ort_inputs.size(),
      ort_output_names_cstr.data(),
      ort_output_names_cstr.size());
}

void InferenceModel(const std::string& model_data,
                    const char* log_id,
                    const ProviderOptions& provider_options,
                    ExpectedEPNodeAssignment expected_ep_assignment,
                    std::unordered_map<std::string, Ort::Value>& feeds,
                    std::vector<Ort::Value>& output_vals,
                    OrtLoggingLevel log_severity,
                    const std::unordered_map<std::string, std::string>& session_option_pairs,
                    std::optional<GraphOptimizationLevel> graph_optimization_level,
                    std::function<void(const Ort::Session&)>* graph_checker,
                    Ort::CustomOpDomain* custom_op_domain) {
  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string& registration_name = "QNNExecutionProvider";
  Ort::SessionOptions session_options;
  if (custom_op_domain != nullptr) {
    session_options.Add(*custom_op_domain);
  }
  if (graph_optimization_level.has_value()) {
    session_options.SetGraphOptimizationLevel(*graph_optimization_level);
  }

  RegisterQnnEpLibrary(registered_ep_device, session_options, registration_name, provider_options);

  session_options.SetLogId(log_id);
  session_options.SetLogSeverityLevel(log_severity);

  if (QNNTestEnvironment::GetInstance().verbose()) {
    session_options.SetLogSeverityLevel(OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE);
  }

  for (auto key_value : session_option_pairs) {
    session_options.AddConfigEntry(key_value.first.c_str(), key_value.second.c_str());
  }

  Ort::RunOptions ort_run_options;
  ort_run_options.SetRunTag(log_id);

  auto provider_type = "QNNExecutionProvider";
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  ScopedOrtSession scoped(std::move(registered_ep_device),
                          Ort::Session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), provider_type, expected_ep_assignment));

  if (graph_checker) {
    (*graph_checker)(scoped.session());
  }

  RunWithEP(scoped.session(), ort_run_options, feeds, output_vals);
}

void VerifyQnnEpModelAssignment(const std::string& model_data,
                                const char* log_id,
                                const ProviderOptions& provider_options,
                                ExpectedEPNodeAssignment expected_ep_assignment,
                                OrtLoggingLevel log_severity) {
  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string registration_name = "QNNExecutionProvider";
  Ort::SessionOptions session_options;

  RegisterQnnEpLibrary(registered_ep_device, session_options, registration_name, provider_options);

  session_options.SetLogId(log_id);
  session_options.SetLogSeverityLevel(log_severity);
  if (QNNTestEnvironment::GetInstance().verbose()) {
    session_options.SetLogSeverityLevel(OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE);
  }

  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");

  // Create the session (loads + compiles the model) and verify EP node assignment. Inference is
  // intentionally not run: these tests assert node-to-EP assignment only. The qti_aisw block ops
  // have no CPU kernel, so there is no meaningful CPU reference to compare against.
  ScopedOrtSession scoped(std::move(registered_ep_device),
                          Ort::Session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), registration_name, expected_ep_assignment));
}

void VerifyMalformedNdIndexShapeIsRejected(const GetTestModelFn& build_model) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build_model);

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  TryEnableQNNSaver(provider_options);

  ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model->model_data, "InvalidNDIndexShape", provider_options,
                                                     ExpectedEPNodeAssignment::None));
}

void VerifyQnnStatefulResetBehavior(const GetTestModelFn& build_test_case,
                                    const char* log_id,
                                    const ProviderOptions& provider_options,
                                    int opset,
                                    const char* reset_input_name) {
  ModelTestBuilder helper;
  build_test_case(helper);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset}, {kMSDomain, 1}, {kQtiAiswDomain, 1}}) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  std::string model_data;
  helper.model_.SerializeToString(&model_data);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string registration_name = "QNNExecutionProvider";
  Ort::SessionOptions session_options;
  RegisterQnnEpLibrary(registered_ep_device, session_options, registration_name, provider_options);
  session_options.SetLogId(log_id);
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");

  ScopedOrtSession scoped(std::move(registered_ep_device),
                          Ort::Session(*GetOrtEnv(), model_data.data(), model_data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(scoped.session(), registration_name, ExpectedEPNodeAssignment::All));

  const auto run_and_copy_outputs = [&]() {
    std::vector<Ort::Value> outputs;
    RunWithEP(scoped.session(), Ort::RunOptions{nullptr}, helper.feeds_, outputs);
    std::vector<std::vector<uint8_t>> output_bytes;
    output_bytes.reserve(outputs.size());
    for (const auto& output : outputs) {
      const auto* data = static_cast<const uint8_t*>(output.GetTensorRawData());
      output_bytes.emplace_back(data, data + output.GetTensorSizeInBytes());
    }
    return output_bytes;
  };

  if (reset_input_name == nullptr) {
    const auto first = run_and_copy_outputs();
    const auto state_retained = run_and_copy_outputs();
    EXPECT_NE(first, state_retained) << "An omitted BlockOp reset defaults to false and must retain state.";
    return;
  }

  auto reset_it = helper.feeds_.find(reset_input_name);
  ASSERT_NE(reset_it, helper.feeds_.end()) << "Missing reset input: " << reset_input_name;
  ASSERT_EQ(reset_it->second.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
  ASSERT_EQ(reset_it->second.GetTypeInfo().GetTensorTypeAndShapeInfo().GetShape().size(), 0U);
  bool* reset = reset_it->second.GetTensorMutableData<bool>();

  *reset = true;
  const auto reset_first = run_and_copy_outputs();
  *reset = false;
  const auto state_retained = run_and_copy_outputs();
  *reset = true;
  const auto reset_again = run_and_copy_outputs();

  EXPECT_EQ(reset_first, reset_again) << "reset=true must restore the initial state in the same session.";
  EXPECT_NE(reset_first, state_retained) << "reset=false must retain state from the preceding run.";
}

void VerifyQnnStatefulRnnNumerics(const GetTestModelFn& build_stateful_case,
                                  const GetTestModelFn& build_reference_case,
                                  const char* log_id,
                                  const ProviderOptions& provider_options,
                                  int opset,
                                  const char* reset_input_name,
                                  const std::vector<std::string>& reference_state_input_names,
                                  float abs_tolerance) {
  const auto serialize_model = [opset](const GetTestModelFn& build_test_case, ModelTestBuilder& helper) {
    build_test_case(helper);
    const std::unordered_map<std::string, int> domain_to_version = {
        {"", opset}, {kMSDomain, 1}, {kQtiAiswDomain, 1}};
    for (const auto& [domain, version] : domain_to_version) {
      const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{helper.model_.add_opset_import()};
      opset_id_proto->set_domain(domain);
      opset_id_proto->set_version(version);
    }
    helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

    std::string model_data;
    helper.model_.SerializeToString(&model_data);
    return model_data;
  };

  ModelTestBuilder stateful_helper;
  const std::string stateful_model_data = serialize_model(build_stateful_case, stateful_helper);
  ModelTestBuilder reference_helper;
  const std::string reference_model_data = serialize_model(build_reference_case, reference_helper);

  RegisteredEpDeviceUniquePtr registered_ep_device;
  const std::string registration_name = "QNNExecutionProvider";
  Ort::SessionOptions qnn_session_options;
  RegisterQnnEpLibrary(registered_ep_device, qnn_session_options, registration_name, provider_options);
  qnn_session_options.SetLogId(log_id);
  qnn_session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  ScopedOrtSession scoped_qnn_session(
      std::move(registered_ep_device),
      Ort::Session(*GetOrtEnv(), stateful_model_data.data(), stateful_model_data.size(), qnn_session_options));
  ASSERT_NO_FATAL_FAILURE(
      VerifyEPNodeAssignment(scoped_qnn_session.session(), registration_name, ExpectedEPNodeAssignment::All));

  Ort::SessionOptions cpu_session_options;
  Ort::Session cpu_session(*GetOrtEnv(), reference_model_data.data(), reference_model_data.size(), cpu_session_options);

  const auto reset_it = stateful_helper.feeds_.find(reset_input_name);
  ASSERT_NE(reset_it, stateful_helper.feeds_.end()) << "Missing reset input: " << reset_input_name;
  ASSERT_EQ(reset_it->second.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
  bool* reset = reset_it->second.GetTensorMutableData<bool>();

  const auto run_and_compare = [&](const char* run_name) -> std::vector<Ort::Value> {
    std::vector<Ort::Value> qnn_outputs;
    RunWithEP(scoped_qnn_session.session(), Ort::RunOptions{nullptr}, stateful_helper.feeds_, qnn_outputs);

    std::vector<Ort::Value> reference_outputs;
    RunWithEP(cpu_session, Ort::RunOptions{nullptr}, reference_helper.feeds_, reference_outputs);
    if (qnn_outputs.size() != reference_outputs.size()) {
      ADD_FAILURE() << "QNN and CPU produced a different number of outputs.";
      return std::vector<Ort::Value>{};
    }
    const std::vector<std::string> output_names = scoped_qnn_session.session().GetOutputNames();
    if (qnn_outputs.size() != output_names.size()) {
      ADD_FAILURE() << "QNN output names do not match QNN outputs.";
      return std::vector<Ort::Value>{};
    }
    for (size_t i = 0; i < qnn_outputs.size(); ++i) {
      VerifyOutput(std::string(run_name) + "/" + output_names[i], reference_outputs[i], qnn_outputs[i],
                   ElementwiseAbsoluteVerifier(abs_tolerance));
    }
    return qnn_outputs;
  };

  *reset = true;
  const std::vector<Ort::Value> first_qnn_outputs = run_and_compare("reset=true");
  ASSERT_EQ(first_qnn_outputs.size(), reference_state_input_names.size() + 1);
  for (size_t i = 0; i < reference_state_input_names.size(); ++i) {
    auto reference_state_it = reference_helper.feeds_.find(reference_state_input_names[i]);
    ASSERT_NE(reference_state_it, reference_helper.feeds_.end())
        << "Missing reference state input: " << reference_state_input_names[i];
    const Ort::Value& qnn_state = first_qnn_outputs[i + 1];
    Ort::Value& reference_state = reference_state_it->second;
    ASSERT_EQ(qnn_state.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(),
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(reference_state.GetTypeInfo().GetTensorTypeAndShapeInfo().GetElementType(),
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    ASSERT_EQ(qnn_state.GetTensorSizeInBytes(), reference_state.GetTensorSizeInBytes());
    std::memcpy(reference_state.GetTensorMutableData<float>(), qnn_state.GetTensorData<float>(),
                qnn_state.GetTensorSizeInBytes());
  }

  *reset = false;
  run_and_compare("reset=false");
}

std::string MakeTestQDQBiasInput(ModelTestBuilder& builder,
                                 const std::string& name,
                                 const TestInputDef<float>& bias_def,
                                 float bias_scale,
                                 bool use_contrib_qdq,
                                 int32_t bias_zero_point) {
  // Bias must be int32 to be detected as a QDQ node unit.
  // We must quantize the data.
  if (bias_def.IsRandomData()) {
    // Create random initializer def that is quantized to int32
    const auto& rand_info = bias_def.GetRandomDataInfo();
    TestInputDef<int32_t> bias_int32_def(bias_def.GetShape(), bias_def.IsInitializer(),
                                         static_cast<int32_t>(rand_info.min / bias_scale) + bias_zero_point,
                                         static_cast<int32_t>(rand_info.max / bias_scale) + bias_zero_point);
    MakeTestInput(builder, name, bias_int32_def);
  } else {
    QNN_ASSERT(bias_def.IsRawData());
    // Create raw data initializer def that is quantized to int32
    const auto& bias_f32_raw = bias_def.GetRawData();
    const size_t num_elems = bias_f32_raw.size();

    std::vector<int32_t> bias_int32_raw(num_elems);
    for (size_t i = 0; i < num_elems; i++) {
      bias_int32_raw[i] = static_cast<int32_t>(bias_f32_raw[i] / bias_scale) + bias_zero_point;
    }

    TestInputDef<int32_t> bias_int32_def(bias_def.GetShape(), bias_def.IsInitializer(), bias_int32_raw);
    MakeTestInput(builder, name, bias_int32_def);
  }

  builder.AddDequantizeLinearNode<int32_t>(
      name + "_dq",
      name.c_str(),
      bias_scale,
      bias_zero_point,
      (name + "_dq_out").c_str(),
      use_contrib_qdq);
  return name + "_dq_out";
}

// TODO: Consider using public DeviceCompatibility API for this function
static BackendSupport GetHTPSupport() {
  return BackendSupport::SUPPORTED;
}

Ort::Status QnnHTPBackendTests::EnsurePlatformAttributes(const Ort::Logger& logger) {
  if (cached_platform_attrs_.has_value()) {
    return Ort::Status();
  }

  QnnPlatformAttributes attrs;
  Ort::Status query_status = QueryQnnPlatformAttributesDirectly(attrs, logger);
  if (!query_status.IsOK()) {
    return query_status;
  }

  auto version_to_string = [](Qnn_Version_t version) {
    return std::to_string(version.major) + "." +
           std::to_string(version.minor) + "." +
           std::to_string(version.patch);
  };

  std::stringstream ss;
  ss << "QNN platform attributes: "
     << "HTP arch: " << attrs.htp_arch
     << ", DLBC supported: " << attrs.dlbc_supported
     << ", VTCM size MB: " << attrs.vtcm_size_mb
     << ", SoC model: " << attrs.soc_model
     << ", SDK version: " << attrs.sdk_version
     << ", Core API version: " << version_to_string(attrs.core_api_version)
     << ", Backend API version: " << version_to_string(attrs.backend_api_version);

  std::cout << ss.str() << std::endl;
  cached_platform_attrs_ = attrs;
  return Ort::Status();
}

void QnnHTPBackendTests::SetUp() {
  if (cached_htp_support_ == BackendSupport::SUPPORTED) {
    return;
  }

  Ort::Logger logger = Ort::Logger();

  if (cached_htp_support_ == BackendSupport::SUPPORT_UNKNOWN) {
    cached_htp_support_ = GetHTPSupport();
  }
  // Determine if HTP backend is supported only if we done so haven't before.
  if (cached_htp_support_ == BackendSupport::UNSUPPORTED) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "QNN HTP backend is not available! Skipping test.");
    GTEST_SKIP();
  } else if (cached_htp_support_ == BackendSupport::SUPPORT_ERROR) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, "Failed to check if QNN HTP backend is available.");
    FAIL();
  }

  Ort::Status query_status = EnsurePlatformAttributes(logger);
  if (!query_status.IsOK()) {
    // Test setup has no backing OrtLogger, including when only QAIRT libraries are staged.
    std::cerr << "QueryQnnPlatformAttributesDirectly failed: " << query_status.GetErrorMessage() << std::endl;
  }
}

// Checks if Qnn Gpu backend can run a graph on the system.
// Creates a one node graph with relu op,
// to check if the GPU backend is available.
static BackendSupport GetGPUSupport() {
  return BackendSupport::SUPPORTED;
}

void QnnGPUBackendTests::SetUp() {
  if (cached_gpu_support_ == BackendSupport::SUPPORTED) {
    return;
  }

  Ort::Logger logger = Ort::Logger();

  // Determine if GPU backend is supported only if we haven't done so before.
  if (cached_gpu_support_ == BackendSupport::SUPPORT_UNKNOWN) {
    cached_gpu_support_ = GetGPUSupport();
  }

  if (cached_gpu_support_ == BackendSupport::UNSUPPORTED) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "QNN GPU backend is not available! Skipping test.");
  } else if (cached_gpu_support_ == BackendSupport::SUPPORT_ERROR) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, "Failed to check if QNN GPU backend is available.");
    FAIL();
  }

  Ort::Status query_status = EnsurePlatformAttributes(logger);
  if (!query_status.IsOK()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                ("QueryQnnPlatformAttributesDirectly failed: " + query_status.GetErrorMessage()).c_str());
  }
}

static BackendSupport GetIRSupport();

BackendSupport QnnHTPBackendTests::IsIRBackendSupported() const {
  if (cached_ir_support_ == BackendSupport::SUPPORT_UNKNOWN) {
    cached_ir_support_ = test::GetIRSupport();
  }

  return cached_ir_support_;
}

BackendSupport QnnCPUBackendTests::IsIRBackendSupported() const {
  if (cached_ir_support_ == BackendSupport::SUPPORT_UNKNOWN) {
    cached_ir_support_ = test::GetIRSupport();
  }

  return cached_ir_support_;
}

// TODO: Consider using public DeviceCompatibility API for this function
static BackendSupport GetCPUSupport() {
  return BackendSupport::SUPPORTED;
}

void QnnCPUBackendTests::SetUp() {
  if (cached_cpu_support_ == BackendSupport::SUPPORTED) {
    return;
  }

  Ort::Logger logger = Ort::Logger();

  // Determine if CPU backend is supported only if we done so haven't before.
  if (cached_cpu_support_ == BackendSupport::SUPPORT_UNKNOWN) {
    cached_cpu_support_ = GetCPUSupport();
  }

  if (cached_cpu_support_ == BackendSupport::UNSUPPORTED) {
    GTEST_SKIP();
  } else if (cached_cpu_support_ == BackendSupport::SUPPORT_ERROR) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, "Failed to check if QNN CPU backend is available.");
    FAIL();
  }
}

void GenieBackendTests::SetUp() {
  // Base fixture — derived fixtures (e.g. GenieSessionTest) are responsible
  // for platform and availability checks.
}

static BackendSupport GetIRSupport() {
  // QnnIr should be able to serialize any model supported by the QNN reference spec.
  // Use a model that works on QnnCpu to verify QnnIr availability.
  return GetCPUSupport();
}

void QnnIRBackendTests::SetUp() {
  if (cached_ir_support_ == BackendSupport::SUPPORTED) {
    return;
  }

  Ort::Logger logger = Ort::Logger();

  // Determine if IR backend is supported only if we done so haven't before.
  if (cached_ir_support_ == BackendSupport::SUPPORT_UNKNOWN) {
    cached_ir_support_ = GetIRSupport();
  }

  if (cached_ir_support_ == BackendSupport::UNSUPPORTED) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "QNN IR backend is not available! Skipping test.");
    GTEST_SKIP();
  } else if (cached_ir_support_ == BackendSupport::SUPPORT_ERROR) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_ERROR, "Failed to check if QNN IR backend is available.");
    FAIL();
  }
}

BackendSupport QnnHTPBackendTests::cached_htp_support_ = BackendSupport::SUPPORT_UNKNOWN;
BackendSupport QnnHTPBackendTests::cached_ir_support_ = BackendSupport::SUPPORT_UNKNOWN;
BackendSupport QnnCPUBackendTests::cached_cpu_support_ = BackendSupport::SUPPORT_UNKNOWN;
BackendSupport QnnCPUBackendTests::cached_ir_support_ = BackendSupport::SUPPORT_UNKNOWN;
BackendSupport QnnIRBackendTests::cached_ir_support_ = BackendSupport::SUPPORT_UNKNOWN;
BackendSupport QnnGPUBackendTests::cached_gpu_support_ = BackendSupport::SUPPORT_UNKNOWN;

std::optional<QnnGPUBackendTests::QnnPlatformAttributes> QnnGPUBackendTests::cached_platform_attrs_ = std::nullopt;

std::optional<QnnHTPBackendTests::QnnPlatformAttributes> QnnHTPBackendTests::cached_platform_attrs_ = std::nullopt;

/**
 * @brief Queries QNN platform attributes by directly calling QNN APIs.
 *
 * This function loads the QNN HTP backend library, and retrieves platform attributes
 * such as version, platform ID, and platform name.
 *
 * @param[out] out
 *   Reference to a QnnPlatformAttributes struct that will be populated with the queried attributes
 *   if the function succeeds.
 * @param[in] logger
 *   Logger instance for logging warnings and errors.
 *
 * @return Status
 *   Returns Status::OK() on success. On failure, returns a Status object with an appropriate error code and message.
 *
 * @error
 *   - If the QNN backend library cannot be loaded, returns an error status.
 *   - If required QNN API symbols cannot be resolved, returns an error status.
 *   - If QNN context initialization or attribute querying fails, returns an error status.
 *   - In all error cases, the output parameter 'out' is not modified.
 */
Ort::Status QnnHTPBackendTests::QueryQnnPlatformAttributesDirectly(QnnHTPBackendTests::QnnPlatformAttributes& out, const Ort::Logger& logger) {
  void* qnn_lib_handle = nullptr;

#if defined(_WIN32)
  const std::string backend_path = "QnnHtp.dll";
#else
  const std::string backend_path = "libQnnHtp.so";
#endif

  // Load QNN HTP backend library using self-contained implementation
  qnn_lib_handle = LoadDynamicLibraryImpl(backend_path);
  if (!qnn_lib_handle) {
    return Ort::Status(("Failed to load QNN HTP backend library: " + backend_path).c_str(), ORT_FAIL);
  }

  // Get QNN interface providers function
  using QnnInterfaceGetProvidersFn_t = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
  QnnInterfaceGetProvidersFn_t qnn_interface_get_providers = nullptr;

  qnn_interface_get_providers = reinterpret_cast<QnnInterfaceGetProvidersFn_t>(
      GetSymbolFromLibraryImpl(qnn_lib_handle, "QnnInterface_getProviders"));
  if (!qnn_interface_get_providers) {
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("Failed to get QnnInterface_getProviders symbol", ORT_FAIL);
  }

  // Get QNN interface
  const QnnInterface_t** interface_providers = nullptr;
  uint32_t num_providers = 0;
  Qnn_ErrorHandle_t qnn_status = qnn_interface_get_providers(&interface_providers, &num_providers);

  if (qnn_status != QNN_SUCCESS || num_providers == 0 || !interface_providers) {
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("QnnInterface_getProviders failed", ORT_FAIL);
  }

  // Use the first provider
  const QnnInterface_t* qnn_interface = interface_providers[0];
  if (!qnn_interface) {
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("QnnInterface_getProviders failed", ORT_FAIL);
  }

  // Extract function pointers from the versioned interface
  auto logCreateFn = qnn_interface->QNN_INTERFACE_VER_NAME.logCreate;
  auto logFreeFn = qnn_interface->QNN_INTERFACE_VER_NAME.logFree;
  auto getPlatformInfoFn = qnn_interface->QNN_INTERFACE_VER_NAME.deviceGetPlatformInfo;
  auto freePlatformInfoFn = qnn_interface->QNN_INTERFACE_VER_NAME.deviceFreePlatformInfo;
  auto backendGetBuildIdFn = qnn_interface->QNN_INTERFACE_VER_NAME.backendGetBuildId;
  auto backendGetApiVersionFn = qnn_interface->QNN_INTERFACE_VER_NAME.backendGetApiVersion;

  // Create a log handle (optional, can pass nullptr)
  Qnn_LogHandle_t log_handle = nullptr;
  if (logCreateFn) {
    qnn_status = logCreateFn(nullptr, QNN_LOG_LEVEL_WARN, &log_handle);
    if (qnn_status != QNN_SUCCESS) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "Failed to create QNN log handle, continuing without logging");
    }
  }

  // Get platform info
  const QnnDevice_PlatformInfo_t* platform_info_ptr = nullptr;
  if (!getPlatformInfoFn) {
    if (log_handle && logFreeFn) {
      logFreeFn(log_handle);
    }
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("deviceGetPlatformInfo function not available", ORT_FAIL);
  }

  qnn_status = getPlatformInfoFn(log_handle, &platform_info_ptr);

  if (qnn_status != QNN_SUCCESS || !platform_info_ptr) {
    if (log_handle && logFreeFn) {
      logFreeFn(log_handle);
    }
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("deviceGetPlatformInfo failed", ORT_FAIL);
  }

  auto ret = Ort::Status();
  // Extract platform attributes
  if (platform_info_ptr->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1) {
    const QnnDevice_PlatformInfoV1_t& p = platform_info_ptr->v1;

    // Get SDK version.
    if (backendGetBuildIdFn) {
      char* backend_build_id = nullptr;
      qnn_status = backendGetBuildIdFn((const char**)&backend_build_id);
      if (qnn_status == QNN_SUCCESS) {
        out.sdk_version = std::string(backend_build_id);
      }
    }

    // Get core and backend API version.
    if (backendGetApiVersionFn) {
      Qnn_ApiVersion_t api_version;
      qnn_status = backendGetApiVersionFn(&api_version);
      if (qnn_status == QNN_SUCCESS) {
        out.core_api_version = api_version.coreApiVersion;
        out.backend_api_version = api_version.backendApiVersion;
      }
    }

    // Extract HTP-specific device info
    for (uint32_t i = 0; i < p.numHwDevices; ++i) {
      const QnnDevice_HardwareDeviceInfo_t& dev = p.hwDevices[i];
      if (dev.version != QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1) continue;

      const QnnDevice_HardwareDeviceInfoV1_t& devV1 = dev.v1;
      const auto* htp_ext = reinterpret_cast<const QnnHtpDevice_DeviceInfoExtension_t*>(devV1.deviceInfoExtension);

      if (htp_ext && htp_ext->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP) {
        const QnnHtpDevice_OnChipDeviceInfoExtension_t& oc = htp_ext->onChipDevice;
        out.vtcm_size_mb = static_cast<uint32_t>(oc.vtcmSize);
        out.soc_model = oc.socModel;
        out.dlbc_supported = oc.dlbcSupport;
        out.htp_arch = oc.arch;
        break;
      }
    }
  } else {
    ret = Ort::Status("Unsupported QNN device platform info version", ORT_FAIL);
  }

  // Free platform info
  if (freePlatformInfoFn) {
    freePlatformInfoFn(log_handle, platform_info_ptr);
  }

  // Free log handle
  if (log_handle && logFreeFn) {
    logFreeFn(log_handle);
  }

  // Unload library
  UnloadDynamicLibraryImpl(qnn_lib_handle);

  return ret;
}

Ort::Status QnnGPUBackendTests::EnsurePlatformAttributes(const Ort::Logger& logger) {
  if (cached_platform_attrs_.has_value()) {
    return Ort::Status();
  }

  QnnPlatformAttributes attrs;
  Ort::Status query_status = QueryQnnPlatformAttributesDirectly(attrs, logger);
  if (!query_status.IsOK()) {
    return query_status;
  }

  std::stringstream ss;
  ss << "QNN platform attributes: "
     << "Adreno tier: " << attrs.adreno_tier
     << ", SDK version: " << attrs.sdk_version;

  std::cout << ss.str() << std::endl;
  cached_platform_attrs_ = attrs;
  return Ort::Status();
}

/**
 * @brief Queries QNN platform attributes by directly calling QNN APIs.
 *
 * This function loads the QNN GPU backend library, and retrieves platform attributes
 * such as version, platform ID, and platform name.
 *
 * @param[out] out
 *   Reference to a QnnPlatformAttributes struct that will be populated with the queried attributes
 *   if the function succeeds.
 * @param[in] logger
 *   Logger instance for logging warnings and errors.
 *
 * @return Status
 *   Returns Status::OK() on success. On failure, returns a Status object with an appropriate error code and message.
 *
 * @error
 *   - If the QNN backend library cannot be loaded, returns an error status.
 *   - If required QNN API symbols cannot be resolved, returns an error status.
 *   - If QNN context initialization or attribute querying fails, returns an error status.
 *   - In all error cases, the output parameter 'out' is not modified.
 */
Ort::Status QnnGPUBackendTests::QueryQnnPlatformAttributesDirectly(QnnGPUBackendTests::QnnPlatformAttributes& out, const Ort::Logger& logger) {
  void* qnn_lib_handle = nullptr;

#if defined(_WIN32)
  const std::string backend_path = "QnnGpu.dll";
#else
  const std::string backend_path = "libQnnGpu.so";
#endif

  // Load QNN GPU backend library using self-contained implementation
  qnn_lib_handle = LoadDynamicLibraryImpl(backend_path);
  if (!qnn_lib_handle) {
    return Ort::Status(("Failed to load QNN GPU backend library: " + backend_path).c_str(), ORT_FAIL);
  }

  // Get QNN interface providers function
  using QnnInterfaceGetProvidersFn_t = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
  QnnInterfaceGetProvidersFn_t qnn_interface_get_providers = nullptr;

  qnn_interface_get_providers = reinterpret_cast<QnnInterfaceGetProvidersFn_t>(
      GetSymbolFromLibraryImpl(qnn_lib_handle, "QnnInterface_getProviders"));
  if (!qnn_interface_get_providers) {
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("Failed to get QnnInterface_getProviders symbol", ORT_FAIL);
  }

  // Get QNN interface
  const QnnInterface_t** interface_providers = nullptr;
  uint32_t num_providers = 0;
  Qnn_ErrorHandle_t qnn_status = qnn_interface_get_providers(&interface_providers, &num_providers);

  if (qnn_status != QNN_SUCCESS || num_providers == 0 || !interface_providers) {
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("QnnInterface_getProviders failed", ORT_FAIL);
  }

  // Use the first provider
  const QnnInterface_t* qnn_interface = interface_providers[0];
  if (!qnn_interface) {
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("QnnInterface_getProviders failed", ORT_FAIL);
  }

  // Extract function pointers from the versioned interface
  auto logCreateFn = qnn_interface->QNN_INTERFACE_VER_NAME.logCreate;
  auto logFreeFn = qnn_interface->QNN_INTERFACE_VER_NAME.logFree;
  auto getPlatformInfoFn = qnn_interface->QNN_INTERFACE_VER_NAME.deviceGetPlatformInfo;
  auto freePlatformInfoFn = qnn_interface->QNN_INTERFACE_VER_NAME.deviceFreePlatformInfo;
  auto backendGetBuildIdFn = qnn_interface->QNN_INTERFACE_VER_NAME.backendGetBuildId;

  // Create a log handle (optional, can pass nullptr)
  Qnn_LogHandle_t log_handle = nullptr;
  if (logCreateFn) {
    qnn_status = logCreateFn(nullptr, QNN_LOG_LEVEL_WARN, &log_handle);
    if (qnn_status != QNN_SUCCESS) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING, "Failed to create QNN log handle, continuing without logging");
    }
  }

  // Get platform info
  const QnnDevice_PlatformInfo_t* platform_info_ptr = nullptr;
  if (!getPlatformInfoFn) {
    if (log_handle && logFreeFn) {
      logFreeFn(log_handle);
    }
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("deviceGetPlatformInfo function not available", ORT_FAIL);
  }

  qnn_status = getPlatformInfoFn(log_handle, &platform_info_ptr);

  if (qnn_status != QNN_SUCCESS || !platform_info_ptr) {
    if (log_handle && logFreeFn) {
      logFreeFn(log_handle);
    }
    UnloadDynamicLibraryImpl(qnn_lib_handle);
    return Ort::Status("deviceGetPlatformInfo failed", ORT_FAIL);
  }

  auto ret = Ort::Status();
  // Extract platform attributes
  if (platform_info_ptr->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1) {
    const QnnDevice_PlatformInfoV1_t& p = platform_info_ptr->v1;

    // Get SDK version.
    if (backendGetBuildIdFn) {
      char* backend_build_id = nullptr;
      qnn_status = backendGetBuildIdFn((const char**)&backend_build_id);
      if (qnn_status == QNN_SUCCESS) {
        out.sdk_version = std::string(backend_build_id);
      }
    }

    // Extract GPU-specific device info
    for (uint32_t i = 0; i < p.numHwDevices; ++i) {
      const QnnDevice_HardwareDeviceInfo_t& dev = p.hwDevices[i];
      if (dev.version != QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1) continue;

      const QnnDevice_HardwareDeviceInfoV1_t& devV1 = dev.v1;
      const auto* gpu_ext = reinterpret_cast<const QnnGpuDevice_DeviceInfoExtension_t*>(devV1.deviceInfoExtension);

      if (gpu_ext && gpu_ext->option == QNN_GPU_DEVICE_INFO_EXTENSION_V1 && gpu_ext->deviceInfoV1.adrenoTier) {
        out.adreno_tier = static_cast<uint32_t>(std::strtoul(gpu_ext->deviceInfoV1.adrenoTier, nullptr, 10));
        break;
      }
    }
  } else {
    ret = Ort::Status("Unsupported QNN device platform info version", ORT_FAIL);
  }

  // Free platform info
  if (freePlatformInfoFn) {
    freePlatformInfoFn(log_handle, platform_info_ptr);
  }

  // Free log handle
  if (log_handle && logFreeFn) {
    logFreeFn(log_handle);
  }

  // Unload library
  UnloadDynamicLibraryImpl(qnn_lib_handle);

  return ret;
}

bool ReduceOpHasAxesInput(const std::string& op_type, int opset_version) {
  static const std::unordered_map<std::string, int> opset_with_axes_as_input = {
      {"ReduceMax", 18},
      {"ReduceMin", 18},
      {"ReduceMean", 18},
      {"ReduceProd", 18},
      {"ReduceSum", 13},
      {"ReduceL2", 18},
      {"ReduceLogSumExp", 18},
      {"ReduceSumSquare", 18},
  };

  const auto it = opset_with_axes_as_input.find(op_type);

  return (it != opset_with_axes_as_input.cend()) && (it->second <= opset_version);
}

void CreateModelInMemory(std::unique_ptr<ModelAndBuilder>& result,
                         const GetTestModelFn& model_build_fn,
                         int opset_version) {
  const std::unordered_map<std::string, int> domain_to_version = {{"", opset_version}, {kMSDomain, 1}};
  result = std::make_unique<ModelAndBuilder>();
  model_build_fn(result->builder);
  for (const auto& [domain, version] : domain_to_version) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{result->builder.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  result->builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  result->builder.model_.SerializeToString(&result->model_data);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
