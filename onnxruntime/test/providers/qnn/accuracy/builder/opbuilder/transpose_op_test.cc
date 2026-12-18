// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Focused HTP accuracy coverage for the standalone Transpose OpBuilder.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/transpose/transpose_specs.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename DataType>
inline GetTestModelFn BuildTransposeModel(TestInputDef<DataType> input_def,
                                          std::vector<ONNX_NAMESPACE::AttributeProto> attrs) {
  return [input_def = std::move(input_def), attrs = std::move(attrs)](ModelTestBuilder& builder) {
    MakeTestInput<DataType>(builder, "input", input_def);
    builder.MakeOutput("Y");
    builder.AddNode("Transpose", "Transpose", {"input"}, {"Y"}, kOnnxDomain, attrs);
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQTransposeModel(
    const TestInputDef<float>& input_def, const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs) {
  return [input_def, attrs](
             ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_qparams) {
    QNN_TEST_UNUSED_PARAMETER(output_qparams);
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string quantized_input =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", qparams.scale, qparams.zero_point);
    builder.AddNode("Transpose", "Transpose", {quantized_input}, {"Y"}, kOnnxDomain, attrs);
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     qparams.scale, qparams.zero_point);
  };
}

inline ProviderOptions TransposeProviderOptions() {
  ProviderOptions options;
  options["backend_type"] = "htp";
  return options;
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeTransposeAttrs(const TransposeSpec& spec) {
  return {test::MakeAttribute("perm", spec.perm)};
}

template <typename DataType>
void RunTransposeAccuracy(const TransposeSpec& spec) {
  TestInputDef<DataType> input_def(spec.input_shape, false,
                                   static_cast<DataType>(spec.input_min), static_cast<DataType>(spec.input_max));
  RunQnnModelTest(BuildTransposeModel(std::move(input_def), MakeTransposeAttrs(spec)), TransposeProviderOptions(),
                  spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All,
                                       ElementwiseAbsoluteVerifier(spec.fp32_tolerance)});
}

void RunTransposeQdqU8Accuracy(const TransposeSpec& spec) {
  TestInputDef<float> input_def(spec.input_shape, false, spec.input_min, spec.input_max);
  const auto attrs = MakeTransposeAttrs(spec);
  auto options = TransposeProviderOptions();
  options["offload_graph_io_quantization"] = "0";
  TestQDQModelAccuracy(BuildTransposeModel(input_def, attrs),
                       BuildQDQTransposeModel<uint8_t>(input_def, attrs),
                       options, spec.opset, ExpectedEPNodeAssignment::All);
}

class QnnAcc_Transpose_AccuracyTest : public QnnHTPBackendTests {};

}  // namespace

TEST_F(QnnAcc_Transpose_AccuracyTest, NormalPerm_QdqU8) {
  RunTransposeQdqU8Accuracy(kTransposeNormalQdqU8);
}

TEST_F(QnnAcc_Transpose_AccuracyTest, NormalPerm_Int32) {
  RunTransposeAccuracy<int32_t>(kTransposeNormalInt32);
}

TEST_F(QnnAcc_Transpose_AccuracyTest, NormalPerm_Fp32) {
  RunTransposeAccuracy<float>(kTransposeNormalFp32);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
