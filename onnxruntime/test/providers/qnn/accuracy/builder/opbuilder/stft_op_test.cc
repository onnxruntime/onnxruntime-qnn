// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<float> MakeStftSignal(const StftSpec& spec) {
  std::vector<float> values(128, 1.0f);
  if (spec.signed_signal) {
    // Fixed binary fractions exercise nonzero spectral components without a
    // random generator or dependence on seed/draw order.
    constexpr float pattern[] = {0.0f, 0.0078125f, -0.015625f, 0.0234375f,
                                 0.0f, -0.0078125f, 0.015625f, -0.0234375f};
    for (size_t i = 0; i < values.size(); ++i) values[i] = pattern[i % 8];
  }
  return values;
}

// Accuracy builds a real ONNX session; direct Snapshot builds a mock NodeUnit.
// Preserve legacy MakeTestInput's raw-data calls and input creation order here.
template <typename Scalar>
void BuildStftModelWithScalar(ModelTestBuilder& builder, const StftSpec& spec) {
  builder.MakeInput<float>("signal", spec.SignalShape(), MakeStftSignal(spec));
  if (spec.constant_step) {
    builder.MakeInitializer<Scalar>("frame_step", {}, std::vector<Scalar>{8});
  } else {
    builder.MakeInput<Scalar>("frame_step", {}, std::vector<Scalar>{8});
  }
  if (spec.has_window) builder.MakeInitializer<float>("window", {16}, std::vector<float>(16, 1.0f));
  if (spec.has_length) {
    if (spec.constant_length) {
      builder.MakeInitializer<Scalar>("frame_length", {}, std::vector<Scalar>{16});
    } else {
      builder.MakeInput<Scalar>("frame_length", {}, std::vector<Scalar>{16});
    }
  }
  std::vector<std::string> inputs{"signal", "frame_step"};
  if (spec.has_window || spec.has_length) inputs.push_back(spec.has_window ? "window" : "");
  if (spec.has_length) inputs.push_back("frame_length");
  builder.MakeOutput("Y");
  if (spec.onesided) {
    builder.AddNode("STFT", "STFT", inputs, {"Y"}, "",
                    {builder.MakeScalarAttribute("onesided", *spec.onesided)});
  } else {
    builder.AddNode("STFT", "STFT", inputs, {"Y"}, "");
  }
}

void BuildStftModel(ModelTestBuilder& builder, const StftSpec& spec) {
  if (spec.scalar_int64) {
    BuildStftModelWithScalar<int64_t>(builder, spec);
  } else {
    BuildStftModelWithScalar<int32_t>(builder, spec);
  }
}

}  // namespace

class QnnAcc_Stft_AccuracyTest : public QnnHTPBackendTests,
                                 public ::testing::WithParamInterface<StftSpec> {};

TEST_P(QnnAcc_Stft_AccuracyTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  // RunQnnModelTest applies this broad legacy FP16/FP32 gate too. Preserve it
  // before diagnostic files are created, including the FP32 fallback cases.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto build = [&spec](ModelTestBuilder& builder) {
    BuildStftModel(builder, spec);
    if (!spec.has_window && spec.has_length) {
      const auto& node = builder.model_.graph().node(0);
      ASSERT_EQ(node.input_size(), 4);
      EXPECT_TRUE(node.input(2).empty());
      EXPECT_EQ(node.input(3), "frame_length");
    }
  };
  if (spec.FallsBack()) {
    // No generated QNN graph: Component owns initializer rejection; the public
    // session must assign no STFT node to QNN and successfully run CPU fallback.
    RunQnnModelTest(build, options, 17,
                    EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-3f)});
    return;
  }
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_stft_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  } cleanup{directory};
  // Diagnostic-only additions to the legacy options, required to defend the
  // paired Snapshot's structure in the full-session Accuracy fallback.
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    ASSERT_TRUE(stream.good());
    nlohmann::json graph;
    stream >> graph;
    ASSERT_NO_FATAL_FAILURE(AssertStftGraph(graph, spec));
  };
  RunQnnModelTest(build, options, 17,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3f), &checker});
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_Stft_AccuracyTest, ::testing::ValuesIn(GetStftSpecs()),
    [](const ::testing::TestParamInfo<StftSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal Accuracy build on legacy HTP platforms
