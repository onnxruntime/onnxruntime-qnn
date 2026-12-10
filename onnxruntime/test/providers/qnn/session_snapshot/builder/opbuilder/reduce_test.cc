// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "test/providers/qnn/infra/reduce_test_utils.h"
#include "test/providers/qnn/infra/reduce_graph_assertions.h"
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
  const auto output = GetReduceL2OutputQuantParams<QType>(s);
  const auto input = GetTestInputQuantParams<QType>(MakeReduceL2InputDef(s));
  AssertSessionSnapshotJson(BuildReduceL2QDQ<QType>(s, output), options, s.opset, s.name, "", __FILE__,
                            [&](const nlohmann::json& graph) {
                              AssertReduceL2Graph(graph, s, input.scale, input.zero_point,
                                                  output[0].scale, output[0].zero_point, true);
                            });
}

}  // namespace

class QnnSnapshot_ReduceL2_SessionTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_SessionTest, Case) {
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
    , QnnSnapshot_ReduceL2_SessionTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

// Preserve common float admission and standalone selector/fusion behavior from
// the CPU legacy cases without migrating the retiring CPU backend runtime.
class QnnSnapshot_ReduceL2_FloatSessionTest : public QnnHTPBackendTests,
                                              public ::testing::WithParamInterface<ReduceL2Spec> {};

TEST_P(QnnSnapshot_ReduceL2_FloatSessionTest, Case) {
  const auto& s = GetParam();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  AssertSessionSnapshotJson(BuildReduceOpTestCase<float>("ReduceL2", MakeReduceL2InputDef(s),
                                                         ReduceOpHasAxesInput("ReduceL2", s.opset),
                                                         s.axes, s.keepdims, false),
                            options, s.opset, s.name, "", __FILE__,
                            [&](const nlohmann::json& graph) { AssertReduceL2Graph(graph, s); });
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceL2_FloatSessionTest, ::testing::ValuesIn(kReduceL2FloatSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

class QnnSnapshot_ReduceL2_SharedAxesSessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_ReduceL2_SharedAxesSessionTest, SharedAxesInitializer_TwoReductions) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  AssertSessionSnapshotJson(BuildReduceL2SharedAxes(), options, 18, "SharedAxesInitializer_TwoReductions",
                            "", __FILE__, AssertReduceL2SharedAxesGraph);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
