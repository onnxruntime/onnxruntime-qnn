// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cmath>
#include <filesystem>
#include <fstream>

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducel2_utils.h"

namespace onnxruntime {
namespace test {

namespace {

// Accuracy owns its float reference and QDQ model builders.
inline GetTestModelFn BuildReduceL2Float(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "input", MakeReduceL2InputDef(spec));
    RecordReduceL2Input(builder);
    std::vector<std::string> inputs{"input"};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.MakeOutput("output");
    builder.AddNode("reduce", "ReduceL2", inputs, {"output"}, "", attrs);
  };
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildReduceL2QDQ(const ReduceL2Spec& spec) {
  return [spec](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& output_params) {
    const auto input_def = MakeReduceL2InputDef(spec);
    MakeTestInput<float>(builder, "input", input_def);
    const auto input_params = GetTestInputQuantParams<QType>(input_def);
    RecordReduceL2Input(builder);
    ASSERT_EQ(output_params.size(), 1u);
    ::testing::Test::RecordProperty("reduce_quantization", nlohmann::json{
                                                               {"input", {{"scale", input_params.scale}, {"zero_point", static_cast<int64_t>(input_params.zero_point)}}},
                                                               {"output", {{"scale", output_params[0].scale}, {"zero_point", static_cast<int64_t>(output_params[0].zero_point)}}}}
                                                               .dump());
    const auto input_qdq = AddQDQNodePair<QType>(builder, "qdq_in", "input", input_params.scale,
                                                 input_params.zero_point, spec.use_ms_domain_qdq);
    std::vector<std::string> inputs{input_qdq};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", static_cast<int64_t>(spec.keepdims))};
    if (ReduceOpHasAxesInput("ReduceL2", spec.opset)) {
      builder.MakeInitializer<int64_t>("axes", {static_cast<int64_t>(spec.axes.size())}, spec.axes);
      inputs.push_back("axes");
      attrs.push_back(MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(spec.noop_with_empty_axes)));
    } else {
      attrs.push_back(MakeAttribute("axes", spec.axes));
    }
    builder.AddNode("reduce", "ReduceL2", inputs, {"reduce_out"}, "", attrs);
    AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_out", "reduce_out", output_params[0].scale,
                                                 output_params[0].zero_point, spec.use_ms_domain_qdq);
  };
}

// Public JSON/Ort assertions also compile in Accuracy builds without internal-symbol access.
template <typename AssertGraph>
inline void AssertReduceGraphDump(const std::filesystem::path& dump_dir, AssertGraph assert_graph) {
  std::vector<std::filesystem::path> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".json" && name.find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  ASSERT_EQ(graphs.size(), 1u) << "Expected the current inference to emit exactly one QNN graph in " << dump_dir;
  std::ifstream input(graphs[0]);
  ASSERT_TRUE(input.is_open());
  const auto graph = nlohmann::json::parse(input);
  assert_graph(graph);
}

inline void AssertReduceL2SharedAxesOutput(const std::vector<Ort::Value>& outputs) {
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const auto& scenario = kReduceL2SharedAxesSpec;
  ASSERT_EQ(info.GetShape(), ReduceL2OutputShape(scenario.reduction));
  ASSERT_EQ(info.GetElementCount(), scenario.expected_output.size());
  const float* data = outputs[0].GetTensorData<float>();
  for (size_t i = 0; i < scenario.expected_output.size(); ++i) {
    EXPECT_TRUE(std::isfinite(data[i]));
    EXPECT_NEAR(data[i], scenario.expected_output[i], scenario.absolute_tolerance);
  }
}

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
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}, {"json_qnn_graph_dir", dump_dir.string()}};
  std::vector<QuantParams<QType>> output_params;
  std::string graph_output_name;
  const auto build_qdq = BuildReduceL2QDQ<QType>(s);
  // Capture the maintained helper's actual CPU-derived output QDQ parameters.
  // Structural assertions must check the model that ran, without another inference.
  const GetTestQDQModelFn<QType> build_model = [&](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    ASSERT_NO_FATAL_FAILURE(build_qdq(builder, params));
    ASSERT_EQ(builder.graph_->output_size(), 1);
    graph_output_name = builder.graph_->output(0).name();
    output_params = params;
  };
  TestQDQModelAccuracy(BuildReduceL2Float(s), build_model, options, s.opset,
                       ExpectedEPNodeAssignment::All, QDQTolerance());
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  const auto input = GetTestInputQuantParams<QType>(MakeReduceL2InputDef(s));
  ASSERT_EQ(output_params.size(), 1u);
  AssertReduceGraphDump(dump_dir, [&](const nlohmann::json& graph) {
    AssertReduceL2Graph(graph, s, input.scale, input.zero_point, output_params[0].scale, output_params[0].zero_point, true,
                        graph_output_name);
  });
}

}  // namespace

// Inherit the legacy fixture and preserve the maintained accuracy helper defaults.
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
  version->set_version(kReduceL2SharedAxesSpec.reduction.opset);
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
