// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
void RunReduceMeanAccuracy(const ReduceMeanSpec& spec) {
  auto options = ReduceMeanProviderOptions();
  // Match the helper's default gate, including its compile-time platform condition.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_reducemean_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  } cleanup{directory};
  options["json_qnn_graph_dir"] = directory.string();
  std::vector<QuantParams<QType>> observed_output_params;
  auto float_model = [&spec](ModelTestBuilder& builder) { BuildReduceMeanFloatModel(builder, spec); };
  auto qdq_model = [&spec, &observed_output_params](ModelTestBuilder& builder,
                                                    std::vector<QuantParams<QType>>& output_params) {
    observed_output_params = output_params;
    BuildReduceMeanQDQModel<QType>(builder, spec, output_params);
  };
  std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    // TestQDQModelAccuracy honors the optional framework dump directory.
    // Keep its normal diagnostic mode usable without weakening graph checks.
    const auto dump_directory = QNNTestEnvironment::GetInstance().dump_json()
                                    ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                                    : directory;
    for (const auto& entry : std::filesystem::directory_iterator(dump_directory)) {
      if (entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log") == std::string::npos) dumps.push_back(entry.path());
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    AssertReduceMeanSessionGraph<QType>(graph, spec, observed_output_params);
  };
  const auto tolerance = spec.tie_rounding_tolerance ? GetV79OrLaterTieRoundingTolerance(8) : QDQTolerance{};
  TestQDQModelAccuracy<QType>(float_model, qdq_model, options, spec.opset, ExpectedEPNodeAssignment::All,
                              tolerance, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check_graph);
}

}  // namespace

class QnnAcc_ReduceMean_AccuracyTest : public QnnHTPBackendTests,
                                       public ::testing::WithParamInterface<ReduceMeanSpec> {};
TEST_P(QnnAcc_ReduceMean_AccuracyTest, Case) {
  if (GetParam().signed_qdq)
    RunReduceMeanAccuracy<int8_t>(GetParam());
  else
    RunReduceMeanAccuracy<uint8_t>(GetParam());
}
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMean_AccuracyTest, ::testing::ValuesIn(kReduceMeanSpecs),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
