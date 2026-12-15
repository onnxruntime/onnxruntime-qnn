// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_graph_assertions.h"

namespace onnxruntime {
namespace test {

namespace {

// Reuse the maintained testcase artifact directory. Remove only previous QNN JSON
// dumps in this testcase's own directory so a failed writer cannot reuse stale output.
std::filesystem::path PrepareReduceAccuracyGraphDump() {
  const auto dump_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.rfind("QNNExecutionProvider_", 0) == 0) {
      std::filesystem::remove(entry.path());
    }
  }
  return dump_dir;
}

template <typename QType>
void RunReduceAccuracy(const ReduceL2Spec& s) {
  const auto dump_dir = PrepareReduceAccuracyGraphDump();
  RunReduceOpQDQTest<QType>("ReduceL2", MakeReduceL2InputDef(s), s.axes, s.keepdims, s.opset,
                            ExpectedEPNodeAssignment::All, s.use_ms_domain_qdq, QDQTolerance(), dump_dir.string());
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  const auto input = GetTestInputQuantParams<QType>(MakeReduceL2InputDef(s));
  const auto output = GetReduceL2OutputQuantParams<QType>(s);
  AssertReduceGraphDump(dump_dir, [&](const nlohmann::json& graph) {
    AssertReduceL2Graph(graph, s, input.scale, input.zero_point, output[0].scale, output[0].zero_point, true);
  });
}

}  // namespace

// Inherit the legacy fixture and call its extracted helper without overriding skips/defaults.
class QnnAcc_ReduceL2_Accuracy_QDQTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<ReduceL2Spec> {};

TEST_P(QnnAcc_ReduceL2_Accuracy_QDQTest, Case) {
  const auto& s = GetParam();
  switch (s.qdq_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      RunReduceAccuracy<uint8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      RunReduceAccuracy<int8_t>(s);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      RunReduceAccuracy<uint16_t>(s);
      break;
    default:
      FAIL() << "Unsupported ReduceL2 QDQ dtype";
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_ReduceL2_Accuracy_QDQTest, ::testing::ValuesIn(kReduceL2QDQSpecs),
    [](const ::testing::TestParamInfo<ReduceL2Spec>& info) { return std::string(info.param.name); });

class QnnAcc_ReduceL2_Accuracy_SharedAxesTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_ReduceL2_Accuracy_SharedAxesTest, SharedAxesInitializer_TwoReductions) {
  const auto dump_dir = PrepareReduceAccuracyGraphDump();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"dump_json_qnn_graph", "1"}, {"json_qnn_graph_dir", dump_dir.string()}};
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
  if (::testing::Test::HasFatalFailure()) return;
  AssertReduceGraphDump(dump_dir, AssertReduceL2SharedAxesGraph);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
