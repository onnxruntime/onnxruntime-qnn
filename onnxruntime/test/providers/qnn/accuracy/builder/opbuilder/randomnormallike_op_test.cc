// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>

#include "gsl/gsl"
#include "test/providers/qnn/test_support/builder/opbuilder/randomnormallike/randomnormallike_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Same-run QDQ oracle from the legacy setup: random algorithms are backend
// dependent, so comparing CPU and QNN sequences would not be meaningful.
template <typename QuantType>
void CheckQuantizedSamples(const Ort::Session& session,
                           const std::unordered_map<std::string, Ort::Value>& feeds,
                           const RandomNormalLikeSpec& spec) {
  OrtIoBinding* raw_binding = nullptr;
  Ort::ThrowOnError(Ort::GetApi().CreateIoBinding(session, &raw_binding));
  auto release_binding = gsl::finally([&]() { Ort::GetApi().ReleaseIoBinding(raw_binding); });
  Ort::UnownedIoBinding binding(raw_binding);
  for (const auto& [name, value] : feeds) binding.BindInput(name.c_str(), value);
  const auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  binding.BindOutput("random_out", memory_info);
  binding.BindOutput("quant_out", memory_info);
  Ort::ThrowOnError(Ort::GetApi().RunWithBinding(session, nullptr, binding));
  binding.SynchronizeOutputs();
  const auto outputs = binding.GetOutputValues();
  ASSERT_EQ(outputs.size(), 2u);
  const auto count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
  ASSERT_EQ(count, 256u);
  ASSERT_EQ(outputs[1].GetTensorTypeAndShapeInfo().GetElementCount(), count);
  const auto* samples = outputs[0].GetTensorData<float>();
  const auto* quantized = outputs[1].GetTensorData<QuantType>();
  const float qmin = static_cast<float>(std::numeric_limits<QuantType>::min());
  const float qmax = static_cast<float>(std::numeric_limits<QuantType>::max());
  size_t low_saturation = 0, high_saturation = 0, interior = 0;
  for (size_t i = 0; i < count; ++i) {
    ASSERT_TRUE(std::isfinite(samples[i]));
    const float rounded = RoundHalfToEven(samples[i] / spec.output_quant_scale) + static_cast<float>(spec.output_zero_point);
    low_saturation += rounded < qmin;
    high_saturation += rounded > qmax;
    interior += rounded > qmin && rounded < qmax;
    EXPECT_EQ(quantized[i], static_cast<QuantType>(std::clamp(rounded, qmin, qmax))) << "sample " << i << ": " << samples[i];
  }
  EXPECT_GT(low_saturation, 0u);
  EXPECT_GT(high_saturation, 0u);
  EXPECT_GT(interior, 0u);
}

void RunRandomNormalLikeAccuracy(const RandomNormalLikeSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_randomnormallike_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  auto cleanup = gsl::finally([&]() {
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  });
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const std::unordered_map<std::string, Ort::Value>* feeds = nullptr;
  auto build = [&spec, &feeds](ModelTestBuilder& builder) {
    BuildRandomNormalLikeModel(builder, spec);
    feeds = &builder.feeds_;
  };
  const std::function<void(const Ort::Session&)> check = [&](const Ort::Session& session) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    ASSERT_NO_FATAL_FAILURE(AssertRandomNormalLikeGraph(graph, spec));
    if (::testing::Test::HasFailure()) return;
    if (spec.output_quant != RandomNormalLikeQuantType::None && spec.output_use == RandomNormalLikeOutputUse::GraphOutput) {
      ASSERT_NE(feeds, nullptr);
      if (spec.output_quant == RandomNormalLikeQuantType::U16)
        CheckQuantizedSamples<uint16_t>(session, *feeds, spec);
      else
        CheckQuantizedSamples<uint8_t>(session, *feeds, spec);
    }
  };
  // All-assignment plus successful inference is the legacy float contract.
  // The exposed QDQ outputs additionally use the same-run numerical oracle.
  RunQnnModelTest(build, options, RandomNormalLikeOpset(spec),
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f), &check},
                  OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, /*verify_outputs=*/false);
}

}  // namespace

class QnnAcc_RandomNormalLike_AccuracyTest : public QnnHTPBackendTests,
                                             public ::testing::WithParamInterface<RandomNormalLikeSpec> {};

TEST_P(QnnAcc_RandomNormalLike_AccuracyTest, Case) {
  RunRandomNormalLikeAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_RandomNormalLike_AccuracyTest, ::testing::ValuesIn(kRandomNormalLikeSpecs),
    [](const ::testing::TestParamInfo<RandomNormalLikeSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build on legacy HTP platforms
