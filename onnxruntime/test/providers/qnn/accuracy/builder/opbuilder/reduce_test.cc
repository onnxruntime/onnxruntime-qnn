// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include "test/providers/qnn/infra/reduce_test_utils.h"

namespace onnxruntime {
namespace test {

// Inherit the legacy fixture and call its extracted helper without overriding skips/defaults.
class QnnAcc_ReduceL2_AccuracyTest : public QnnHTPBackendTests,
                                     public ::testing::WithParamInterface<ReduceL2Spec> {};

TEST_P(QnnAcc_ReduceL2_AccuracyTest, Case) {
  const auto& s = GetParam();
  const auto input = MakeReduceL2InputDef(s);
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceOpQDQTest<uint8_t>("ReduceL2", input, s.axes, s.keepdims, s.opset,
                                  ExpectedEPNodeAssignment::All, s.use_ms_domain_qdq);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceOpQDQTest<int8_t>("ReduceL2", input, s.axes, s.keepdims, s.opset,
                                 ExpectedEPNodeAssignment::All, s.use_ms_domain_qdq);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceOpQDQTest<uint16_t>("ReduceL2", input, s.axes, s.keepdims, s.opset,
                                   ExpectedEPNodeAssignment::All, s.use_ms_domain_qdq);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceL2_AccuracyTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceL2_SharedAxesTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_ReduceL2_SharedAxesTest, SharedAxesInitializer_TwoReductions) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  ModelTestBuilder builder;
  BuildReduceL2SharedAxes()(builder);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto* version = builder.model_.add_opset_import();
  version->set_domain("");
  version->set_version(18);
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model;
  ASSERT_TRUE(builder.model_.SerializeToString(&model));
  std::vector<Ort::Value> cpu_outputs;
  InferenceModelCPU(model, "ReduceL2_shared_axes_cpu", builder.feeds_, cpu_outputs);
  AssertReduceL2SharedAxesOutput(cpu_outputs);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  std::vector<Ort::Value> qnn_outputs;
  InferenceModel(model, "ReduceL2_shared_axes_qnn", options, ExpectedEPNodeAssignment::All,
                 builder.feeds_, qnn_outputs);
  AssertReduceL2SharedAxesOutput(qnn_outputs);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
