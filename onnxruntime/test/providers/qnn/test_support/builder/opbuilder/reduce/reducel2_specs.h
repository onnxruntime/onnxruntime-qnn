// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "onnxruntime_c_api.h"
#include "nlohmann/json.hpp"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

// Retain the shared legacy reduction setup and execution defaults for every
// reduce_test.cc caller; focused ReduceL2 scenarios reuse the same functions.
// Evidence metadata only: input generation, models, defaults and inference remain unchanged.
inline void RecordReduceTestInput(const ModelTestBuilder& builder) {
  const auto& input = builder.feeds_.at("input");
  const auto count = input.GetTensorTypeAndShapeInfo().GetElementCount();
  const float* data = input.GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_input_data", nlohmann::json(std::vector<float>(data, data + count)).dump());
}

/**
 * Creates a graph with a single reduce operator (e.g., ReduceSum, ReduceMin, etc.). Reduce operators take the
 * axes of reduction as either a node attribute or an optional input (depending on opset).
 *
 * \param reduce_op_type The string denoting the reduce operator's type (e.g., "ReduceSum").
 * \param input_def The input definition (shape, data, etc.)
 * \param axes_as_input True if the "axes" are specified as a node input.
 * \param axes The axes of reduction.
 * \param keepdims True if the output's rank should match the input. This is a node attribute that defaults to true.
 * \param noop_with_empty_axes True if empty axes should force the node to act as a NoOp (no operation).
 *                             This is a node attribute that defaults to false.
 * \param domain The domain to assign to the graph node.
 *
 * \return A function that builds the graph with the provided builder.
 */
template <typename DataType>
static GetTestModelFn BuildReduceOpTestCase(const std::string& reduce_op_type,
                                            const TestInputDef<DataType>& input_def,
                                            bool axes_as_input, std::vector<int64_t> axes, bool keepdims,
                                            bool noop_with_empty_axes) {
  return [reduce_op_type, input_def, axes_as_input, axes, keepdims,
          noop_with_empty_axes](ModelTestBuilder& builder) {
    // Inputs
    MakeTestInput<DataType>(builder, "input", input_def);
    if constexpr (std::is_same_v<DataType, float>) {
      if (reduce_op_type == "ReduceL2") RecordReduceTestInput(builder);
    }

    std::vector<std::string> input_names;
    input_names.push_back("input");

    // Axes input (initializer) for newer opsets.
    if (axes_as_input) {
      const std::string axes_name = "axes";
      builder.MakeInitializer<int64_t>(axes_name, {static_cast<int64_t>(axes.size())}, axes);
      input_names.push_back(axes_name);
    }

    // Attributes
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
    attrs.push_back(test::MakeAttribute("keepdims", static_cast<int64_t>(keepdims)));

    if (!axes_as_input) {
      // Older opsets have "axes" as a node attribute.
      attrs.push_back(test::MakeAttribute("axes", axes));
    } else {
      attrs.push_back(test::MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(noop_with_empty_axes)));
    }

    // Node
    builder.MakeOutput("output");
    builder.AddNode("reduce", reduce_op_type, input_names, {"output"}, "", attrs);
  };
}

/**
 * Runs a ReduceOp model on the QNN CPU/NPU backend. Checks the graph node assignment, and that inference
 * outputs for QNN and CPU match.
 *
 * \param op_type The ReduceOp type (e.g., ReduceSum).
 * \param input_def The input definition (shape, data, etc.)
 * \param axes The axes of reduction.
 * \param keepdims Common attribute for all reduce operations.
 * \param opset The opset version. Some opset versions have "axes" as an attribute or input.
 * \param expected_ep_assignment How many nodes are expected to be assigned to QNN (All, Some, or None)
 * \param fp32_abs_err Error tolerance.
 * \param enable_fp16 Enable fp32 model with FP16 precision on NPU.
 */
template <typename DataType>
static void RunReduceTest(const std::string& op_type,
                          const TestInputDef<DataType>& input_def,
                          const std::vector<int64_t>& axes,
                          bool keepdims,
                          int opset,
                          ExpectedEPNodeAssignment expected_ep_assignment,
                          float fp32_abs_err = 1e-5f,
                          bool enable_fp16 = false) {
  ProviderOptions provider_options;
  provider_options["offload_graph_io_quantization"] = "0";
  if (enable_fp16) {
    provider_options["backend_type"] = "htp";
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
#if defined(__linux__) && !defined(__aarch64__)
    provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
    provider_options["enable_htp_fp16_precision"] = "1";
  } else {
    provider_options["backend_type"] = "cpu";
  }

  RunQnnModelTest(BuildReduceOpTestCase<DataType>(op_type,
                                                  input_def,  //{2, 2},  // input shape
                                                  ReduceOpHasAxesInput(op_type, opset),
                                                  axes,  //{0, 1},  // axes
                                                  keepdims,
                                                  false),  // noop_with_empty_axes
                  provider_options,
                  opset,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err)});
}

// Creates the following graph if axes is an input (newer opsets):
//                                _______________________
//    input (f32) -> Q -> DQ ->  |                       | -> Q -> DQ -> output (f32)
// axes (int32, initializer) ->  |       Reduce___       |
//                               |_______________________|
//
// Creates the following graph if axes is an attribute (older opsets):
//                                _______________________
//    input (f32) -> Q -> DQ ->  |                       | -> Q -> DQ -> output (f32)
//                               |       Reduce___       |
//                               |_______________________|
//
template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildQDQReduceOpTestCase(const std::string& reduce_op_type,
                                                      const TestInputDef<float>& input_def,
                                                      bool axes_as_input, const std::vector<int64_t>& axes, bool keepdims,
                                                      bool noop_with_empty_axes, bool use_ms_domain_qdq = false) {
  return [reduce_op_type, input_def, axes_as_input, axes, keepdims,
          noop_with_empty_axes, use_ms_domain_qdq](ModelTestBuilder& builder,
                                                   std::vector<QuantParams<QuantType>>& output_qparams) {
    // input -> Q -> DQ ->
    MakeTestInput<float>(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    if (reduce_op_type == "ReduceL2") {
      RecordReduceTestInput(builder);
      ASSERT_EQ(output_qparams.size(), 1u);
      ::testing::Test::RecordProperty("reduce_quantization", nlohmann::json{
                                                                 {"input", {{"scale", input_qparams.scale}, {"zero_point", static_cast<int64_t>(input_qparams.zero_point)}}},
                                                                 {"output", {{"scale", output_qparams[0].scale}, {"zero_point", static_cast<int64_t>(output_qparams[0].zero_point)}}}}
                                                                 .dump());
    }
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point,
                                  use_ms_domain_qdq);

    // -> ReduceOp (e.g., ReduceSum) ->
    std::vector<std::string> input_names;
    input_names.push_back(input_qdq);

    if (axes_as_input) {
      const std::string axes_name = "axes";
      builder.MakeInitializer<int64_t>(axes_name, {static_cast<int64_t>(axes.size())}, axes);
      input_names.push_back(axes_name);
    }

    // Attributes
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
    attrs.push_back(test::MakeAttribute("keepdims", static_cast<int64_t>(keepdims)));

    if (axes_as_input) {
      attrs.push_back(test::MakeAttribute("noop_with_empty_axes", static_cast<int64_t>(noop_with_empty_axes)));
    } else {
      attrs.push_back(test::MakeAttribute("axes", axes));
    }

    const std::string reduce_out = "reduce_out";
    builder.AddNode("reduce", reduce_op_type, input_names, {reduce_out}, "", attrs);

    // -> Q -> DQ -> final output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
        builder, "qdq_out", reduce_out, output_qparams[0].scale, output_qparams[0].zero_point, use_ms_domain_qdq);
  };
}

/**
 * Runs a ReduceOp model on the QNN HTP backend. Checks the graph node assignment, and that inference
 * outputs for QNN and CPU match.
 *
 * \param op_type The ReduceOp type (e.g., ReduceSum).
 * \param input_def The input definition (shape, data, etc.).
 * \param axes The axes input (or attribute).
 * \param keepdims Common attribute for all reduce operations.
 * \param opset The opset version. Some opset versions have "axes" as an attribute or input.
 * \param expected_ep_assignment How many nodes are expected to be assigned to QNN (All, Some, or None)
 * \param fp32_abs_err Error tolerance.
 */
template <typename QuantType>
static void RunReduceOpQDQTest(const std::string& op_type,
                               const TestInputDef<float>& input_def,
                               const std::vector<int64_t>& axes,
                               bool keepdims,
                               int opset,
                               ExpectedEPNodeAssignment expected_ep_assignment,
                               bool use_ms_domain_qdq = false,
                               QDQTolerance tolerance = QDQTolerance(),
                               const std::string& graph_dump_dir = "") {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  // Optional evidence output only; legacy callers keep their original options/defaults.
  if (!graph_dump_dir.empty()) provider_options["json_qnn_graph_dir"] = graph_dump_dir;

  constexpr bool noop_with_empty_axes = false;
  const bool axes_as_input = ReduceOpHasAxesInput(op_type, opset);  // Later opsets have "axes" as an input.

  TestQDQModelAccuracy(BuildReduceOpTestCase<float>(op_type, input_def, axes_as_input, axes, keepdims,
                                                    noop_with_empty_axes),
                       BuildQDQReduceOpTestCase<QuantType>(op_type, input_def, axes_as_input, axes, keepdims,
                                                           noop_with_empty_axes, use_ms_domain_qdq),
                       provider_options,
                       opset,
                       expected_ep_assignment,
                       tolerance);
}

struct ReduceL2Spec {
  const char* name;
  ONNXTensorElementDataType qdq_dtype;
  std::vector<int64_t> input_shape;
  bool random_input;
  float minimum;
  float maximum;
  std::vector<int64_t> axes;
  bool keepdims;
  int opset;
  bool use_ms_domain_qdq;
};

// Exact legacy identities, including distinct opsets, dtype and keepdims profiles.
inline const std::vector<ReduceL2Spec> kReduceL2FloatSpecs{
    {"ReduceL2Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, false},
    {"ReduceL2Opset13", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 13, false},
};
inline const std::vector<ReduceL2Spec> kReduceL2QDQSpecs{
    {"ReduceL2U8Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, false},
    {"ReduceL2S8Opset13", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {3, 3}, false, -10.0f, 20.0f, {0, 1}, true, 13, false},
    {"ReduceL2U8Opset13_NoKeepDims", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {3, 3}, false, -10.0f, 10.0f, {1}, false, 13, false},
    {"ReduceL2U16Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, true},
};

inline std::vector<int64_t> ReduceL2OutputShape(const ReduceL2Spec& spec) {
  std::vector<int64_t> output;
  for (size_t index = 0; index < spec.input_shape.size(); ++index) {
    bool reduced = false;
    for (auto axis : spec.axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
      if (axis == static_cast<int64_t>(index)) reduced = true;
    }
    if (!reduced)
      output.push_back(spec.input_shape[index]);
    else if (spec.keepdims)
      output.push_back(1);
  }
  return output;
}

inline TestInputDef<float> MakeReduceL2InputDef(const ReduceL2Spec& spec) {
  if (spec.random_input) return TestInputDef<float>(spec.input_shape, false, spec.minimum, spec.maximum);
  const auto count = std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
  return TestInputDef<float>(spec.input_shape, false, GetFloatDataInRange(spec.minimum, spec.maximum, static_cast<size_t>(count)));
}

inline GetTestModelFn BuildReduceL2Float(const ReduceL2Spec& spec) {
  return BuildReduceOpTestCase<float>("ReduceL2", MakeReduceL2InputDef(spec), ReduceOpHasAxesInput("ReduceL2", spec.opset),
                                      spec.axes, spec.keepdims, false);
}

// Same CPU reference and quantization derivation used by TestQDQModelAccuracy.
template <typename QType>
inline std::vector<QuantParams<QType>> GetReduceL2OutputQuantParams(const ReduceL2Spec& spec) {
  ModelTestBuilder builder;
  BuildReduceL2Float(spec)(builder);
  const std::unordered_map<std::string, int> versions{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : versions) {
    auto* entry = builder.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  builder.model_.SerializeToString(&model_data);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model_data, "ReduceL2_reference", builder.feeds_, outputs);
  if (outputs.size() != 1u) throw std::runtime_error("ReduceL2 reference must have one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("ReduceL2 reference must be float32");
  const float* data = outputs[0].GetTensorData<float>();
  ::testing::Test::RecordProperty("reduce_float_reference", nlohmann::json(std::vector<float>(data, data + info.GetElementCount())).dump());
  return {GetDataQuantParams<QType>(gsl::span<const float>(data, info.GetElementCount()))};
}

template <typename QType>
inline GetTestModelFn BuildReduceL2QDQ(const ReduceL2Spec& spec, std::vector<QuantParams<QType>> output_params) {
  auto build = BuildQDQReduceOpTestCase<QType>("ReduceL2", MakeReduceL2InputDef(spec), ReduceOpHasAxesInput("ReduceL2", spec.opset),
                                               spec.axes, spec.keepdims, false, spec.use_ms_domain_qdq);
  return [build = std::move(build), output_params = std::move(output_params)](ModelTestBuilder& builder) mutable {
    build(builder, output_params);
  };
}

inline GetTestModelFn BuildReduceL2SharedAxes() {
  return [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("A", {2, 2}, {3.0f, 4.0f, 5.0f, 12.0f});
    builder.MakeInput<float>("B", {2, 2}, {8.0f, 15.0f, 7.0f, 24.0f});
    builder.MakeInitializer<int64_t>("axes", {1}, {1});
    const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("keepdims", int64_t{0}), MakeAttribute("noop_with_empty_axes", int64_t{0})};
    builder.AddNode("reduce_A", "ReduceL2", {"A", "axes"}, {"norm_A"}, "", attrs);
    builder.AddNode("reduce_B", "ReduceL2", {"B", "axes"}, {"norm_B"}, "", attrs);
    builder.AddNode("add", "Add", {"norm_A", "norm_B"}, {"output"});
    builder.MakeOutput("output");
    // The ONNX initializer is shared; each builder may materialize its own QNN axes parameter.
    ASSERT_EQ(builder.graph_->initializer_size(), 1);
    EXPECT_EQ(builder.graph_->initializer(0).name(), "axes");
    ASSERT_EQ(builder.graph_->node_size(), 3);
    EXPECT_EQ(builder.graph_->node(0).input(1), "axes");
    EXPECT_EQ(builder.graph_->node(1).input(1), "axes");
    EXPECT_EQ(builder.graph_->node(0).input(0), "A");
    EXPECT_EQ(builder.graph_->node(1).input(0), "B");
  };
}

}  // namespace test
}  // namespace onnxruntime
