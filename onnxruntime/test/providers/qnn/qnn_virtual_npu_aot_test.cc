// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/onnx_ctx_model_helper.h"
#endif

namespace onnxruntime {
namespace test {

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
TEST(QnnEpContextSourceTests, RecognizesCanonicalAndLegacyNames) {
  for (const char* source : {"QNNExecutionProvider", "QNN", "qnnexecutionprovider",
                             "QnN", "qairtexport", "QaIrTeXpOrT"}) {
    EXPECT_TRUE(qnn::IsQnnEpContextSource(source)) << source;
  }
}

TEST(QnnEpContextSourceTests, RejectsOtherProvidersAndUnknownSuffixes) {
  for (const char* source : {"", "CPUExecutionProvider", "OtherExecutionProvider.virtual",
                             "QNNExecutionProvider.virtual", "qnnexecutionprovider.virtual",
                             "QNNExecutionProvider.other", "QNNExecutionProvider.virtual.other", "Qairtexport.other", "Qairtexport.virtual",
                             "MyQNN", "MyQNN.virtual"}) {
    EXPECT_FALSE(qnn::IsQnnEpContextSource(source)) << source;
  }
}
#endif

#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC)) && defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
namespace {

const OrtEpDevice* FindNpuDevice(Ort::Env& env, const char* ep_name, bool is_virtual) {
  const auto& api = Ort::GetApi();
  for (const auto& device : env.GetEpDevices()) {
    const auto* hardware = api.EpDevice_Device(device);
    const char* value = api.GetKeyValue(api.HardwareDevice_Metadata(hardware), "is_virtual");
    const bool virtual_device = value != nullptr && std::string(value) == "1";
    if (std::string(device.EpName()) == ep_name &&
        api.HardwareDevice_Type(hardware) == OrtHardwareDeviceType_NPU && virtual_device == is_virtual) {
      return device;
    }
  }
  return nullptr;
}

void UnregisterEpLibrary(Ort::Env& env, const char* name) {
  OrtStatus* status = Ort::GetApi().UnregisterExecutionProviderLibrary(env, name);
  if (status != nullptr) {
    ADD_FAILURE() << Ort::GetApi().GetErrorMessage(status);
    Ort::GetApi().ReleaseStatus(status);
  }
}

class QnnVirtualNpuAotTests : public QnnHTPBackendTests {
 protected:
  void RunRoundTrip(const char* compile_name, const char* load_name, bool embed,
                    const char* source_override = nullptr, bool expect_load_failure = false) {
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
    Ort::Env& env = *GetOrtEnv();
    QnnScopedTempDir temp_dir;
    const auto context_path = temp_dir.path() / "abs_ctx.onnx";
    const ProviderOptions provider_options{{"backend_type", "htp"},
                                           {"offload_graph_io_quantization", "0"},
                                           {"num_graph_prepare_threads", "1"}};

    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, [](ModelTestBuilder& builder) {
      builder.MakeInput<Ort::Float16_t>("input", {1, 4},
                                      {Ort::Float16_t(-2.0f), Ort::Float16_t(-1.0f),
                                       Ort::Float16_t(0.0f), Ort::Float16_t(4.0f)});
      builder.AddNode("abs", "Abs", {"input"}, {"output"});
      builder.MakeOutput<Ort::Float16_t>("output", std::vector<int64_t>{1, 4}); }, 13);

    {
      const std::string registration{compile_name};
      const std::string virtual_suffix{".virtual"};
      const bool enable_virtual_devices = registration.size() < virtual_suffix.size() ||
                                          registration.compare(registration.size() - virtual_suffix.size(),
                                                               virtual_suffix.size(), virtual_suffix) != 0;
      if (enable_virtual_devices) {
        env.RegisterExecutionProviderLibrary("QNNExecutionProvider.virtual", ORT_TSTR("onnxruntime_providers_qnn.dll"));
      }
      auto disable_virtual_devices = gsl::finally([&]() {
        if (enable_virtual_devices) UnregisterEpLibrary(env, "QNNExecutionProvider.virtual");
      });
      env.RegisterExecutionProviderLibrary(compile_name, ORT_TSTR("onnxruntime_providers_qnn.dll"));
      auto unregister = gsl::finally([&]() { UnregisterEpLibrary(env, compile_name); });
      const OrtEpDevice* virtual_npu = FindNpuDevice(env, compile_name, true);
      ASSERT_NE(virtual_npu, nullptr) << "No virtual NPU advertised";
      Ort::SessionOptions options;
      options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
      options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
      options.AddConfigEntry("ep.context_enable", "1");
      options.AddConfigEntry("ep.context_embed_mode", embed ? "1" : "0");
      options.AddConfigEntry("ep.context_file_path", context_path.string().c_str());
      options.AppendExecutionProvider_V2(env, {Ort::ConstEpDevice(virtual_npu)}, provider_options);
      Ort::Session session(env, model->model_data.data(), model->model_data.size(), options);
    }

    ONNX_NAMESPACE::ModelProto context;
    {
      std::ifstream stream(context_path, std::ios::binary);
      ASSERT_TRUE(stream.good());
      ASSERT_TRUE(context.ParseFromIstream(&stream));
    }
    ASSERT_EQ(context.graph().node_size(), 1);
    auto* node = context.mutable_graph()->mutable_node(0);
    ASSERT_EQ(node->op_type(), "EPContext");
    bool found_source = false;
    bool found_binary = false;
    for (auto& attribute : *node->mutable_attribute()) {
      if (attribute.name() == "source") {
        EXPECT_EQ(attribute.s(), "QNNExecutionProvider");
        if (source_override != nullptr) attribute.set_s(source_override);
        found_source = true;
      } else if (attribute.name() == "ep_cache_context") {
        ASSERT_FALSE(attribute.s().empty());
        if (!embed) {
          const auto binary_path = context_path.parent_path() / attribute.s();
          ASSERT_TRUE(std::filesystem::exists(binary_path));
          EXPECT_GT(std::filesystem::file_size(binary_path), 0u);
        }
        found_binary = true;
      }
    }
    ASSERT_TRUE(found_source);
    ASSERT_TRUE(found_binary);
    bool found_compatibility = false;
    for (const auto& entry : context.metadata_props()) {
      if (entry.key() == std::string("ep_compatibility_info.") + compile_name) {
        EXPECT_FALSE(entry.value().empty());
        found_compatibility = true;
      }
    }
    EXPECT_TRUE(found_compatibility);
    if (source_override != nullptr) {
      std::ofstream stream(context_path, std::ios::binary);
      ASSERT_TRUE(context.SerializeToOstream(&stream));
    }

    {
      env.RegisterExecutionProviderLibrary(load_name, ORT_TSTR("onnxruntime_providers_qnn.dll"));
      auto unregister = gsl::finally([&]() { UnregisterEpLibrary(env, load_name); });
      const OrtEpDevice* physical_npu = FindNpuDevice(env, load_name, false);
      ASSERT_NE(physical_npu, nullptr) << "No physical NPU advertised";
      Ort::SessionOptions options;
      options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
      options.AddConfigEntry("session.disable_model_compile", "1");
      options.AppendExecutionProvider_V2(env, {Ort::ConstEpDevice(physical_npu)}, provider_options);
      if (expect_load_failure) {
        EXPECT_THROW({ Ort::Session session(env, context_path.c_str(), options); }, Ort::Exception);
        return;
      }
      Ort::Session session(env, context_path.c_str(), options);
      std::array<Ort::Float16_t, 4> input{Ort::Float16_t(-2.0f), Ort::Float16_t(-1.0f),
                                          Ort::Float16_t(0.0f), Ort::Float16_t(4.0f)};
      const std::array<int64_t, 2> shape{1, 4};
      auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      auto tensor = Ort::Value::CreateTensor(memory, input.data(), input.size(), shape.data(), shape.size());
      const char* inputs[]{"input"};
      const char* outputs[]{"output"};
      auto results = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
      ASSERT_EQ(results.size(), 1u);
      EXPECT_EQ(results[0].GetTensorTypeAndShapeInfo().GetShape(), (std::vector<int64_t>{1, 4}));
      ASSERT_EQ(results[0].GetTensorTypeAndShapeInfo().GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
      const auto* actual = results[0].GetTensorData<Ort::Float16_t>();
      const std::array<float, 4> expected{2.0f, 1.0f, 0.0f, 4.0f};
      for (size_t index = 0; index < expected.size(); ++index) {
        EXPECT_EQ(actual[index].val, Ort::Float16_t(expected[index]).val) << index;
      }
    }
  }
};

TEST_F(QnnVirtualNpuAotTests, VirtualAliasExternalToCanonical) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider", false);
}

TEST_F(QnnVirtualNpuAotTests, VirtualAliasEmbeddedToCanonical) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider", true);
}

TEST_F(QnnVirtualNpuAotTests, VirtualAliasExternalToSameRegistration) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider.virtual", false);
}

TEST_F(QnnVirtualNpuAotTests, CanonicalExternalToCanonical) {
  RunRoundTrip("QNNExecutionProvider", "QNNExecutionProvider", false);
}

TEST_F(QnnVirtualNpuAotTests, LegacySourceToCanonical) {
  RunRoundTrip("QNNExecutionProvider", "QNNExecutionProvider", false, "QNN");
}

TEST_F(QnnVirtualNpuAotTests, QairtExportSourceExternalToCanonical) {
  RunRoundTrip("QNNExecutionProvider", "QNNExecutionProvider", false, "qairtexport");
}

TEST_F(QnnVirtualNpuAotTests, QairtExportSourceEmbeddedToCanonical) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider", true, "QaIrTeXpOrT");
}

TEST_F(QnnVirtualNpuAotTests, RejectsMixedCaseVirtualContextSource) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider", false, "QnNeXeCuTiOnPrOvIdEr.ViRtUaL", true);
}

TEST_F(QnnVirtualNpuAotTests, CustomVirtualExternalToCanonical) {
  RunRoundTrip("MyQNN.virtual", "QNNExecutionProvider", false);
}

TEST_F(QnnVirtualNpuAotTests, CustomVirtualEmbeddedToCanonical) {
  RunRoundTrip("MyQNN.virtual", "QNNExecutionProvider", true);
}

TEST_F(QnnVirtualNpuAotTests, CustomRegistrationExternalToCanonical) {
  RunRoundTrip("MyQNN", "QNNExecutionProvider", false);
}

TEST_F(QnnVirtualNpuAotTests, CustomRegistrationEmbeddedToCanonical) {
  RunRoundTrip("MyQNN", "QNNExecutionProvider", true);
}

TEST_F(QnnVirtualNpuAotTests, CustomRuntimeRegistrationExternal) {
  RunRoundTrip("MyQNN.virtual", "MyQNN", false);
}

TEST_F(QnnVirtualNpuAotTests, CustomRuntimeRegistrationEmbedded) {
  RunRoundTrip("QNNExecutionProvider.virtual", "MyQNN", true);
}

TEST_F(QnnVirtualNpuAotTests, RejectsVirtualContextSourceExternal) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider", false, "QNNExecutionProvider.virtual", true);
}

TEST_F(QnnVirtualNpuAotTests, RejectsVirtualContextSourceEmbedded) {
  RunRoundTrip("QNNExecutionProvider.virtual", "QNNExecutionProvider", true, "QNNExecutionProvider.virtual", true);
}

}  // namespace
#endif

}  // namespace test
}  // namespace onnxruntime
