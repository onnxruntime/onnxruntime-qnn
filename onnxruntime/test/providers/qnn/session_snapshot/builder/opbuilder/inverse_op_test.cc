// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "gtest/gtest.h"
#define QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT
#include "test/providers/qnn/test_support/builder/opbuilder/inverse/inverse_utils.h"
#undef QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {

namespace {

// Session Snapshot computes the same CPU-derived output range as Accuracy.
void GetInverseOutputQuantParams(const TestInputDef<float>& input,
                                 std::vector<QuantParams<uint8_t>>& params) {
  std::unique_ptr<ModelAndBuilder> reference;
  CreateModelInMemory(reference, BuildOpTestCase<float>("Inverse_node", "Inverse", {input}, {}, {}, kMSDomain), 18);
  ASSERT_NE(reference, nullptr);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(reference->model_data, "inverse_snapshot_reference", reference->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  params = {GetDataQuantParams<uint8_t>(gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
}

}  // namespace

class QnnSnapshot_Inverse_SessionTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<InverseSpec> {};

TEST_P(QnnSnapshot_Inverse_SessionTest, Case) {
  const auto& spec = GetParam();
  const auto input = MakeInverseInput(spec);
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // This session path actually compiles; retain the corresponding legacy
  // QDQ default gate. Direct op-builder Snapshots have no numerical gate.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  std::vector<QuantParams<uint8_t>> output_params;
  ASSERT_NO_FATAL_FAILURE(GetInverseOutputQuantParams(input, output_params));
  ASSERT_EQ(output_params.size(), 1u);
  const auto input_params = GetTestInputQuantParams<uint8_t>(input);
  RecordProperty("input_data", nlohmann::json(input.GetRawData()).dump());
  RecordProperty("input_scale", nlohmann::json(input_params.scale).dump());
  RecordProperty("input_zero_point", std::to_string(input_params.zero_point));
  RecordProperty("output_scale", nlohmann::json(output_params[0].scale).dump());
  RecordProperty("output_zero_point", std::to_string(output_params[0].zero_point));
  auto qdq = BuildQDQInverseTestCase<uint8_t>({input}, {}, true);
  GetTestModelFn build = [qdq, output_params](ModelTestBuilder& builder) mutable { qdq(builder, output_params); };
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  auto check = [shape = spec.shape, input_params, output_params](const nlohmann::json& graph) {
    ASSERT_NO_FATAL_FAILURE(AssertInverseQdqGraph(graph, shape, input_params, output_params[0]));
  };
  AssertSessionSnapshotJson(build, options, 18, spec.name, "session_snapshot/builder/opbuilder/inverse", check);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Inverse_SessionTest, ::testing::ValuesIn(kInverseQdqSpecs),
    [](const ::testing::TestParamInfo<InverseSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // Internal symbols and legacy HTP compile gates
