// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lrn/lrn_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void MakeLRNOutputQuantParams(const TestInputDef<float>& input, const LrnSpec& spec,
                              std::vector<QuantParams<uint8_t>>& params) {
  std::unique_ptr<ModelAndBuilder> reference;
  CreateModelInMemory(reference, BuildLRNFp32Model(input, spec), 13);
  ASSERT_NE(reference, nullptr);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(reference->model_data, "lrn_snapshot_reference", reference->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(info.GetShape(), spec.shape);
  params = {GetDataQuantParams<uint8_t>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
}

}  // namespace

class QnnSnapshot_LRN_SessionTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<LrnSpec> {};

TEST_P(QnnSnapshot_LRN_SessionTest, Case) {
  const auto& spec = GetParam();
  if (std::string(spec.name) == "LRNSize3") {
    QNN_SKIP_TEST_ON_ARM64("QDQ accuracy below tolerance on v79 and v81 devices");
  } else if (std::string(spec.name) == "LRNSize5") {
    QNN_SKIP_TEST_ON_AARCH64("QDQ accuracy below tolerance on v79 device");
  }
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  const auto input = MakeLRNInput(spec);
  std::vector<QuantParams<uint8_t>> output_params;
  ASSERT_NO_FATAL_FAILURE(MakeLRNOutputQuantParams(input, spec, output_params));
  ASSERT_EQ(output_params.size(), 1u);
  const auto qdq = BuildLRNQDQU8Model(input, spec);
  GetTestModelFn build = [qdq, output_params](ModelTestBuilder& builder) mutable { qdq(builder, output_params); };
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  auto check = [spec, input_params = GetTestInputQuantParams<uint8_t>(input), output_params](const nlohmann::json& graph) {
    ASSERT_NO_FATAL_FAILURE(AssertLRNQDQU8Graph(graph, spec, input_params, output_params[0]));
  };
  AssertSessionSnapshotJson(build, options, 13, spec.name, "", check, __FILE__);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_LRN_SessionTest, ::testing::ValuesIn(kLrnSessionSpecs),
    [](const ::testing::TestParamInfo<LrnSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif
