// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Focused HTP QDQ accuracy and fallback-routing coverage for ArgMax and ArgMin.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <string>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/argmax_argmin/argmax_argmin_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

std::vector<ONNX_NAMESPACE::AttributeProto> MakeArgMaxArgMinAttributes(const ArgMaxMinSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
  if (spec.axis) attrs.push_back(test::MakeAttribute("axis", *spec.axis));
  if (spec.keepdims) attrs.push_back(test::MakeAttribute("keepdims", *spec.keepdims));
  return attrs;
}

template <typename QType>
GetTestQDQModelFn<QType> BuildArgMaxArgMinQDQModel(
    const std::string& op_type, TestInputDef<float> input_def,
    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs) {
  return [op_type, input_def, attrs](ModelTestBuilder& builder,
                                     std::vector<QuantParams<QType>>& output_qparams) {
    QNN_TEST_UNUSED_PARAMETER(output_qparams);
    MakeTestInput(builder, "X", input_def);
    const QuantParams<QType> input_qparams = GetTestInputQuantParams<QType>(input_def);
    const std::string x_dq_name =
        AddQDQNodePair<QType>(builder, "qdq1", "X", input_qparams.scale, input_qparams.zero_point);
    builder.AddNode("argm", op_type, {x_dq_name.c_str()}, {"Y"}, "", attrs);
    builder.MakeOutput("Y");
  };
}

void RunArgMaxArgMinQDQU8Accuracy(const std::string& op_type, TestInputDef<float> input_def,
                                  const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                  ExpectedEPNodeAssignment expected_assignment,
                                  const ArgMaxMinSpec* spec = nullptr) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  std::unique_ptr<QnnScopedTempDir> staging;
  std::filesystem::path directory;
  std::map<std::filesystem::path, std::filesystem::file_time_type> previous_write_times;
  std::function<void(const Ort::Session&)> checker;
  if (spec) {
    staging = std::make_unique<QnnScopedTempDir>();
    directory = QNNTestEnvironment::GetInstance().dump_json()
                    ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs()
                    : staging->path();
    previous_write_times = GetQnnGraphDumpWriteTimes(directory);
    provider_options["json_qnn_graph_dir"] = directory.string();
    checker = [&](const Ort::Session&) {
      nlohmann::json graph;
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphDump(directory, graph, previous_write_times));
      AssertArgMaxArgMinGraph(graph, *spec);
    };
  }

  TestQDQModelAccuracy(
      BuildOpTestCase<float>(op_type + "_node", op_type, {input_def}, {}, attrs),
      BuildArgMaxArgMinQDQModel<uint8_t>(op_type, input_def, attrs), provider_options,
      /*opset=*/kArgMaxMinOpset, expected_assignment, QDQTolerance(),
      OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, spec ? &checker : nullptr);
}

void RunArgMaxArgMinSpecsAccuracy(const std::vector<ArgMaxMinSpec>& specs) {
  for (const auto& spec : specs) {
    SCOPED_TRACE(spec.op_type);
    RunArgMaxArgMinQDQU8Accuracy(spec.op_type,
                                 TestInputDef<float>(spec.input_shape, false, kArgMaxMinInputMin, kArgMaxMinInputMax),
                                 MakeArgMaxArgMinAttributes(spec), ExpectedEPNodeAssignment::All, &spec);
  }
}

class QnnAcc_ArgMaxMin_AccuracyTest : public QnnHTPBackendTests {};

}  // namespace

TEST_F(QnnAcc_ArgMaxMin_AccuracyTest, DefaultAttrs_QdqU8) {
  RunArgMaxArgMinSpecsAccuracy(kArgMaxMinDefaultAttrsSpecs);
}

TEST_F(QnnAcc_ArgMaxMin_AccuracyTest, AxisLast_QdqU8) {
  RunArgMaxArgMinSpecsAccuracy(kArgMaxMinAxisLastSpecs);
}

TEST_F(QnnAcc_ArgMaxMin_AccuracyTest, KeepDimsFalse_QdqU8) {
  RunArgMaxArgMinSpecsAccuracy(kArgMaxMinKeepDimsFalseSpecs);
}

TEST_F(QnnAcc_ArgMaxMin_AccuracyTest, SelectLastIndexNonZero_FallsBack) {
  auto input = TestInputDef<float>({1, 3, 4, 4}, false, -10.0f, 10.0f);
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{test::MakeAttribute("select_last_index", int64_t{1})};
  RunArgMaxArgMinQDQU8Accuracy("ArgMax", input, attrs, ExpectedEPNodeAssignment::None);
  RunArgMaxArgMinQDQU8Accuracy("ArgMin", std::move(input), attrs, ExpectedEPNodeAssignment::None);
}

TEST_F(QnnAcc_ArgMaxMin_AccuracyTest, RankGreaterThanFour_FallsBack) {
  auto input = TestInputDef<float>({1, 3, 4, 4, 4}, false, -10.0f, 10.0f);
  RunArgMaxArgMinQDQU8Accuracy("ArgMax", input, {}, ExpectedEPNodeAssignment::None);
  RunArgMaxArgMinQDQU8Accuracy("ArgMin", std::move(input), {}, ExpectedEPNodeAssignment::None);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
