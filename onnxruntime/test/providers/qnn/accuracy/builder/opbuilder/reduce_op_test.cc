// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducesum_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Scenario construction stays local to this tier; only input/settings/assertions are shared.
GetTestModelFn BuildReduceFloatModel(const ReduceSpec& spec) {
  return [spec](ModelTestBuilder& model) {
    MakeTestInput<float>(model, "input", MakeReduceInputDef(spec));
    std::vector<std::string> inputs{"input"};
    if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.MakeOutput("output");
    model.AddNode("reduce", spec.op_type, inputs, {"output"}, "", MakeReduceAttributes(spec));
    if (spec.shared_axes) {
      model.MakeOutput("output_peer");
      model.AddNode("reduce_peer", spec.op_type, inputs, {"output_peer"}, "", MakeReduceAttributes(spec, true));
    }
  };
}

template <typename QType>
GetTestQDQModelFn<QType> BuildReduceQdqModel(const ReduceSpec& spec) {
  return [spec](ModelTestBuilder& model, std::vector<QuantParams<QType>>& output_params) {
    ASSERT_EQ(output_params.size(), spec.shared_axes ? 2u : 1u);
    const auto input = MakeReduceInputDef(spec);
    MakeTestInput<float>(model, "input", input);
    const auto params = GetTestInputQuantParams<QType>(input);
    const auto qdq_input = AddQDQNodePair<QType>(model, "qdq_in", "input", params.scale, params.zero_point);
    std::vector<std::string> inputs{qdq_input};
    if (ReduceOpHasAxesInput(spec.op_type, spec.opset)) {
      model.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
    }
    model.AddNode("reduce", spec.op_type, inputs, {"reduce_out"}, "", MakeReduceAttributes(spec));
    AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out", "reduce_out",
                                                 output_params[0].scale, output_params[0].zero_point);
    if (spec.shared_axes) {
      model.AddNode("reduce_peer", spec.op_type, inputs, {"reduce_out_peer"}, "", MakeReduceAttributes(spec, true));
      AddQDQNodePairWithOutputAsGraphOutput<QType>(model, "qdq_out_peer", "reduce_out_peer",
                                                   output_params[1].scale, output_params[1].zero_point);
    }
  };
}

// Local graph-dump staging follows the maintained Accuracy graph-checker pattern.
// Helper-default skips run before staging; callers keep their original execution helpers.
struct ReduceAccuracyDump {
  std::filesystem::path directory;
  ReduceAccuracyDump() {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    directory = std::filesystem::temp_directory_path() /
                ("qnn_reduce_accuracy_" + std::string(info->test_suite_name()) + "." + info->name());
    std::filesystem::create_directories(directory);
  }
  ~ReduceAccuracyDump() {
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  }
  void Check(const std::function<void(const nlohmann::json&)>& assertion) const {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    nlohmann::json graph;
    stream >> graph;
    ASSERT_NO_FATAL_FAILURE(assertion(graph));
  }
};

template <typename QType>
void RunQdqReduceAccuracy(const ReduceSpec& spec) {
  auto options = ReduceHtpOptions(spec);
  // Match the default skip_v68_qdq=true before creating any temporary files.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  const auto assignment = ExpectedEPNodeAssignment::All;
  const auto tolerance = spec.tie_rounding_tolerance ? GetV79OrLaterTieRoundingTolerance(8) : QDQTolerance();
  ReduceAccuracyDump dump;
  options["json_qnn_graph_dir"] = dump.directory.string();
  std::vector<QuantParams<QType>> output_params;
  const auto input_params = GetTestInputQuantParams<QType>(MakeReduceInputDef(spec));
  const auto build = BuildReduceQdqModel<QType>(spec);
  auto checked_build = [&](ModelTestBuilder& model, std::vector<QuantParams<QType>>& params) {
    output_params = params;  // Actual CPU-derived params supplied by the maintained helper.
    build(model, params);
  };
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.Check([&](const nlohmann::json& graph) { AssertQdqReduceGraph(graph, spec, input_params, output_params); });
  };
  TestQDQModelAccuracy<QType>(BuildReduceFloatModel(spec), checked_build, options, spec.opset, assignment, tolerance,
                              OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

void RunReduceAccuracy(const ReduceSpec& spec) {
  if (spec.profile == ReduceProfile::Fp32AsFp16) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
    auto options = ReduceHtpOptions(spec);
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
    ReduceAccuracyDump dump;
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = dump.directory.string();
    std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
      dump.Check([&](const nlohmann::json& graph) { AssertFloatReduceGraph(graph, spec, 0x0232u); });
    };
    RunQnnModelTest(BuildReduceFloatModel(spec), options, spec.opset,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.03f), &checker});
  } else if (spec.profile == ReduceProfile::S8) {
    RunQdqReduceAccuracy<int8_t>(spec);
  } else {
    RunQdqReduceAccuracy<uint8_t>(spec);
  }
}

}  // namespace

class QnnAcc_ReduceMax_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnAcc_ReduceMax_AccuracyTest, Case) { RunReduceAccuracy(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceMax_AccuracyTest, ::testing::ValuesIn(kReduceMaxHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceSum_AccuracyTest : public QnnHTPBackendTests,
                                      public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnAcc_ReduceSum_AccuracyTest, Case) { RunReduceAccuracy(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceSum_AccuracyTest, ::testing::ValuesIn(kReduceSumHtpSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceSumEnhancement_AccuracyTest : public QnnHTPBackendTests,
                                                 public ::testing::WithParamInterface<ReduceSpec> {};
TEST_P(QnnAcc_ReduceSumEnhancement_AccuracyTest, Case) { RunReduceAccuracy(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceSumEnhancement_AccuracyTest, ::testing::ValuesIn(kReduceSumEnhancementSpecs),
    [](const ::testing::TestParamInfo<ReduceSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal focused tier build
