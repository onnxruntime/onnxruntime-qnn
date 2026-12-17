// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
void RunReduceSessionSnapshot(const ReduceL2Spec& s) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Same effective default as legacy TestQDQModelAccuracy<QuantType>.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  const auto output = GetReduceL2OutputQuantParams<QType>(s, BuildReduceL2Float(s));
  const auto input = GetTestInputQuantParams<QType>(MakeReduceL2InputDef(s));
  std::string graph_output_name;
  const auto check_graph = [&](const nlohmann::json& graph) {
    AssertReduceL2Graph(graph, s, input.scale, input.zero_point,
                        output[0].scale, output[0].zero_point, true, graph_output_name);
  };
  const auto build_qdq = BuildReduceL2QDQ<QType>(s);
  const auto build_model = [build_qdq, output_params = output, &graph_output_name](ModelTestBuilder& builder) mutable {
    ASSERT_NO_FATAL_FAILURE(build_qdq(builder, output_params));
    ASSERT_EQ(builder.graph_->output_size(), 1);
    graph_output_name = builder.graph_->output(0).name();
  };
  AssertSessionSnapshotJson(build_model, options, s.opset, s.name, "", check_graph, __FILE__);
}

}  // namespace

class QnnSnapshot_ReduceL2_Session_QDQTest : public QnnHTPBackendTests,
                                             public ::testing::WithParamInterface<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_Session_QDQTest, Case) {
  const auto& s = GetParam();
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceSessionSnapshot<uint8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceSessionSnapshot<int8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceSessionSnapshot<uint16_t>(s);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceL2_Session_QDQTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceL2_Session_SharedAxesTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_ReduceL2_Session_SharedAxesTest, SharedAxesInitializer_TwoReductions) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  const auto& s = kReduceL2SharedAxesSpec.reduction;
  AssertSessionSnapshotJson(BuildReduceL2SharedAxes(), options, s.opset, s.name,
                            "", AssertReduceL2SharedAxesGraph, __FILE__);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
