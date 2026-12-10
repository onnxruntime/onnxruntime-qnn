// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/logical_compare_test_models.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/logical_compare_specs.h"

namespace onnxruntime::test {
namespace {

ProviderOptions LogicalCompareOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

GetTestModelFn BuildEqualTruthValues(const LogicalCompareSpec& spec, bool cast_output) {
  return [spec, cast_output](ModelTestBuilder& builder) {
    auto build = cast_output ? BuildQDQEqualToCastTestCase()
                             : BuildQDQLogicalOpTestCase<uint8_t>(spec.op_type, spec.shape);
    build(builder);
    const size_t count = std::accumulate(spec.shape.begin(), spec.shape.end(), size_t{1}, std::multiplies<size_t>{});
    std::vector<float> input0(count), input1(count);
    // Exact, non-saturating quantization bins: true, false, true, false.
    for (size_t i = 0; i < count; ++i) {
      input0[i] = spec.scale * ((i % 4 < 2) ? 20.0f : 60.0f);
      input1[i] = spec.scale * ((i % 4 == 0 || i % 4 == 3) ? 20.0f : 60.0f);
    }
    CreateMLValue<float>(nullptr, spec.shape, input0, builder.feeds_.at("input0"));
    CreateMLValue<float>(nullptr, spec.shape, input1, builder.feeds_.at("input1"));
    RecordLogicalCompareInputs(builder);
  };
}

void RunEqualTruthValues(const LogicalCompareSpec& spec, bool cast_output) {
  auto build = BuildEqualTruthValues(spec, cast_output);
  const std::function<void(const Ort::Session&)> verify = [build, spec, cast_output](const Ort::Session& session) {
    ModelTestBuilder builder;
    build(builder);
    const char* input_names[] = {"input0", "input1"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(std::move(builder.feeds_.at("input0")));
    inputs.push_back(std::move(builder.feeds_.at("input1")));
    const char* output_names[] = {"output"};
    Ort::UnownedSession run_session{session};
    auto outputs = run_session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(), output_names, 1);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), cast_output ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    EXPECT_EQ(info.GetShape(), spec.shape);
    const auto count = info.GetElementCount();
    for (size_t i = 0; i < count; ++i) {
      const bool expected = i % 2 == 0;
      if (cast_output)
        EXPECT_EQ(outputs[0].GetTensorData<float>()[i], expected ? 1.0f : 0.0f) << i;
      else
        EXPECT_EQ(outputs[0].GetTensorData<bool>()[i], expected) << i;
    }
  };
  RunQnnModelTest(build, LogicalCompareOptions(), spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0), &verify});
}

}  // namespace

class QnnAcc_LogicalCompare_AccuracyTest : public QnnHTPBackendTests,
                                           public ::testing::WithParamInterface<LogicalCompareSpec> {};
// Shared Accuracy routing and golden qualification recognize Accuracy_<variant>Test.
class QnnAcc_LogicalCompare_Accuracy_CastTest : public QnnHTPBackendTests {};
class QnnAcc_LogicalCompare_Accuracy_TruthValuesTest : public QnnHTPBackendTests {};

TEST_P(QnnAcc_LogicalCompare_AccuracyTest, Case) {
  const auto& spec = GetParam();
  // RunQnnModelTest retains the legacy helper-default skip/options/verifier.
  RunQnnModelTest(BuildQDQLogicalOpTestCase<uint8_t>(spec.op_type, spec.shape),
                  LogicalCompareOptions(), spec.opset, EPVerificationParams{ExpectedEPNodeAssignment::All});
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_LogicalCompare_AccuracyTest, ::testing::ValuesIn(kLogicalCompareSpecs),
    [](const ::testing::TestParamInfo<LogicalCompareSpec>& i) { return std::string(i.param.name); });

TEST_F(QnnAcc_LogicalCompare_Accuracy_CastTest, EqualToCast4D) {
  // Preserve the legacy tolerance in this parity identity. Exact truth values
  // belong to the separately named enhancement below.
  RunQnnModelTest(BuildQDQEqualToCastTestCase(), LogicalCompareOptions(), kEqualToCastSpec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1)});
}

TEST_F(QnnAcc_LogicalCompare_Accuracy_TruthValuesTest, LogicalOpEqual4D_TruthValues) {
  RunEqualTruthValues(kLogicalCompareSpecs[0], false);
}

TEST_F(QnnAcc_LogicalCompare_Accuracy_TruthValuesTest, EqualToCast4D_TruthValues) {
  RunEqualTruthValues(kEqualToCastSpec, true);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
