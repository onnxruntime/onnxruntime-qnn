// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

// Direct OpBuilder tests use the literals without full ORT-internal headers.
// Session tiers opt in before including this header to keep those headers
// separate from the QNN EP mock/context API used by direct Snapshots.
#if !defined(ORT_MINIMAL_BUILD) && defined(QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT)
#include "test/providers/qnn/qnn_test_utils.h"
#include "nlohmann/json.hpp"
#endif

namespace onnxruntime {
namespace test {

// Names retain legacy case identity. CPU-only runtime behavior is excluded;
// its distinct batch shapes have common Snapshot and HTP Accuracy owners.
struct InverseSpec {
  const char* name;
  std::vector<int64_t> shape;
  bool qdq;
  float min;
  float max;
  std::vector<float> data{};
  std::vector<float> expected{};
};

inline const std::vector<InverseSpec> kInverseCpuShapeSpecs = {
    {"Inverse_2d_test", {2, 2}, false, -100.f, 100.f},
    {"Inverse_3d_test", {5, 2, 2}, false, -100.f, 100.f},
    {"Inverse_4d_test", {1, 5, 2, 2}, false, -100.f, 100.f}};

inline const std::vector<InverseSpec> kInverseFp32Specs = {
    {"Inverse_2d", {2, 2}, false, -100.f, 100.f},
    {"Inverse_3d", {10, 2, 2}, false, -100.f, 100.f},
    {"Inverse_4d", {1, 10, 2, 2}, false, -100.f, 100.f}};

inline const std::vector<InverseSpec> kInverseQdqSpecs = {
    {"Inverse_qdq_2d", {2, 2}, true, -10.f, 10.f},
    {"Inverse_qdq_3d", {10, 2, 2}, true, -10.f, 10.f},
    {"Inverse_qdq_4d", {1, 10, 2, 2}, true, -10.f, 10.f}};

// Literal data isolates determinant sign and independence across batches.
inline const std::vector<InverseSpec> kInverseEnhancementSpecs = {
    {"MixedDeterminantsIndependentBatches", {2, 2, 2}, false, 0.f, 0.f, {1.f, 2.f, 3.f, 4.f, 4.f, 1.f, 2.f, 3.f}, {-2.f, 1.f, 1.5f, -0.5f, 0.3f, -0.1f, -0.2f, 0.4f}}};

#if !defined(ORT_MINIMAL_BUILD) && defined(QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT)

// Focused session support preserves legacy model construction and defaults.
// The original helpers remain in inverse_test.cc. Properties and optional graph
// checks observe the setup without adding reference inference.
// Runs a model with a Inverse operator on the QNN CPU backend. Checks the graph node assignment
// and that inference outputs for QNN EP and CPU EP match.
template <typename DataType>
static void RunInverseTest(const std::vector<TestInputDef<DataType>>& input_defs,
                           const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                           ExpectedEPNodeAssignment expected_ep_assignment,
                           float fp32_abs_err = 1e-5,
                           const std::string& backend_name = "cpu",
                           int opset = 13,
                           const std::string& graph_dump_dir = "",
                           const std::function<void(const Ort::Session&)>* graph_checker = nullptr) {
  ProviderOptions provider_options;

  provider_options["backend_type"] = backend_name;
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8350);

  if (!graph_dump_dir.empty()) {
    provider_options["dump_json_qnn_graph"] = "1";
    provider_options["json_qnn_graph_dir"] = graph_dump_dir;
  }

  ::testing::Test::RecordProperty("input_data", nlohmann::json(input_defs[0].GetRawData()).dump());

  RunQnnModelTest(BuildOpTestCase<DataType>("Inverse_node", "Inverse", input_defs, {}, attrs, kMSDomain),  // Inverse Op exist in kMSDomain
                  provider_options,
                  opset,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err), graph_checker});
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
// Returns a function that builds a model with a QDQ Inverse node.
template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildQDQInverseTestCase(const std::vector<TestInputDef<float>>& input_defs,
                                                     const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                     bool use_contrib_qdq = false,
                                                     std::vector<QuantParams<QuantType>>* observed_output_params = nullptr) {
  return [input_defs, attrs, use_contrib_qdq, observed_output_params](ModelTestBuilder& builder,
                                                                      std::vector<QuantParams<QuantType>>& output_qparams) {
    builder.graph_->set_name("qdq_inverse_graph");
    if (observed_output_params != nullptr) {
      *observed_output_params = output_qparams;
    }

    // Process input 0
    MakeTestInput(builder, "X", input_defs[0]);
    QuantParams<QuantType> input0_qparams = GetTestInputQuantParams<QuantType>(input_defs[0]);
    ::testing::Test::RecordProperty("input_data", nlohmann::json(input_defs[0].GetRawData()).dump());
    ::testing::Test::RecordProperty("input_scale", nlohmann::json(input0_qparams.scale).dump());
    ::testing::Test::RecordProperty("input_zero_point", std::to_string(input0_qparams.zero_point));
    ::testing::Test::RecordProperty("output_scale", nlohmann::json(output_qparams[0].scale).dump());
    ::testing::Test::RecordProperty("output_zero_point", std::to_string(output_qparams[0].zero_point));
    std::string input0_qdq = AddQDQNodePair<QuantType>(builder, "qdq_x", "X", input0_qparams.scale,
                                                       input0_qparams.zero_point, use_contrib_qdq);

    // Op -> Y
    std::vector<ONNX_NAMESPACE::AttributeProto> attributes = attrs;
    builder.AddNode("inverse",
                    "Inverse",
                    {input0_qdq},
                    {"Y"},
                    kMSDomain,
                    attributes);

    // Y -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder,
                                                     "qdq_out",
                                                     "Y",
                                                     output_qparams[0].scale,
                                                     output_qparams[0].zero_point,
                                                     use_contrib_qdq);
  };
}

template <typename QuantType>
static void RunQDQInverseOpTest(const TestInputDef<float>& input_defs,
                                const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                ExpectedEPNodeAssignment expected_ep_assignment,
                                QDQTolerance tolerance = QDQTolerance(),  // Default 0.4%
                                int opset = 18,
                                const std::string& graph_dump_dir = "",
                                std::function<void(const Ort::Session&)>* graph_checker = nullptr,
                                std::vector<QuantParams<QuantType>>* observed_output_params = nullptr) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  if (!graph_dump_dir.empty()) {
    provider_options["dump_json_qnn_graph"] = "1";
    provider_options["json_qnn_graph_dir"] = graph_dump_dir;
  }

  TestQDQModelAccuracy(BuildOpTestCase<float>("Inverse_node", "Inverse", {input_defs}, {}, attrs, kMSDomain),  // Inverse Op exist in kMSDomain
                       BuildQDQInverseTestCase<QuantType>({input_defs}, attrs, true, observed_output_params),
                       provider_options,
                       opset,
                       expected_ep_assignment,
                       tolerance,
                       OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                       "", {}, std::nullopt, graph_checker);
}

#endif

inline TestInputDef<float> MakeInverseInput(const InverseSpec& spec) {
  if (!spec.data.empty()) {
    return TestInputDef<float>(spec.shape, false, spec.data);
  }
  RandomValueGenerator generator{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  return TestInputDef<float>(spec.shape, false, generator.Uniform<float>(spec.shape, spec.min, spec.max));
}

inline QDQTolerance InverseQdqTolerance(const InverseSpec& spec) {
#if defined(_M_ARM64) || defined(_M_ARM64EC)
  if (spec.shape.size() > 2) return QDQTolerance(0.008f);
#else
  QNN_TEST_UNUSED_PARAMETER(spec);
#endif
  return QDQTolerance();
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
// Session Snapshot needs the same CPU-derived output range as Accuracy.
// Do not substitute the input range or a convenient fixed quantization scale.
inline void GetInverseOutputQuantParams(const TestInputDef<float>& input,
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
#endif

#endif  // Full ORT session support

}  // namespace test
}  // namespace onnxruntime
