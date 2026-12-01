// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <string>

#include <gsl/util>
#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

// Returns a function that creates a graph with a QDQ Gather operator.
template <typename QuantType, typename IndicesType>
GetTestQDQModelFn<QuantType> BuildQDQGatherTestCase(const TestInputDef<float>& input_def,
                                                    const TestInputDef<IndicesType>& indices_def,
                                                    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                    bool use_contrib_qdq = false) {
  return [input_def, indices_def, attrs, use_contrib_qdq](ModelTestBuilder& builder,
                                                          std::vector<QuantParams<QuantType>>& output_qparams) {
    builder.graph_->set_name("qdq_gather_graph");

    // input (fp32) -> Q -> DQ ->
    MakeTestInput(builder, "X", input_def);
    QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string x_qdq = AddQDQNodePair<QuantType>(builder, "qdq_x", "X",
                                                        input_qparams.scale, input_qparams.zero_point, use_contrib_qdq);

    // indices input
    MakeTestInput(builder, "I", indices_def);

    // Gather op
    builder.AddNode(
        "gather",
        "Gather",
        {x_qdq, "I"},
        {"Y"},
        "",
        attrs);

    // NOTE: Input and output quantization parameters must be equal for Gather.
    output_qparams[0] = input_qparams;  // Overwrite!

    // Y -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
        builder, "qdq_out", "Y", output_qparams[0].scale,
        output_qparams[0].zero_point, use_contrib_qdq);
  };
}

template <typename QuantType, typename IndicesType>
GetTestQDQModelFn<QuantType> BuildQDQGatherNdTestCase(const TestInputDef<float>& input_def,
                                                      const TestInputDef<IndicesType>& indices_def,
                                                      const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                      bool use_contrib_qdq = false) {
  return [input_def, indices_def, attrs, use_contrib_qdq](ModelTestBuilder& builder,
                                                          std::vector<QuantParams<QuantType>>& output_qparams) {
    QNN_TEST_UNUSED_PARAMETER(use_contrib_qdq);  // Build using standard ONNX Q/DQ nodes.

    builder.graph_->set_name("qdq_gathernd_graph");

    // input (fp32) -> Q -> DQ ->
    MakeTestInput(builder, "X", input_def);
    QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string x_qdq = AddQDQNodePair<QuantType>(builder, "qdq_x", "X",
                                                        input_qparams.scale, input_qparams.zero_point);

    // indices input
    MakeTestInput(builder, "I", indices_def);

    // GatherND op
    builder.AddNode(
        "gathernd",
        "GatherND",
        {x_qdq, "I"},
        {"Y"},
        "",
        attrs);

    // NOTE: Input and output quantization parameters must be equal for GatherND.
    output_qparams[0] = input_qparams;  // Overwrite!

    // Y -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
        builder, "qdq_out", "Y", output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename QuantType, typename IndicesType>
GetTestModelFn BuildTwoGatherSharedIndicesTestCase(const TestInputDef<float>& input_def0,
                                                   const TestInputDef<float>& input_def1,
                                                   const TestInputDef<IndicesType>& indices_def,
                                                   const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs) {
  return [input_def0, input_def1, indices_def, attrs](ModelTestBuilder& builder) {
    // Create inputs using string names
    MakeTestInput(builder, "X0", input_def0);
    MakeTestInput(builder, "X1", input_def1);
    MakeTestInput(builder, "I", indices_def);

    // First Gather op
    builder.AddNode(
        "gather0",
        "Gather",
        {"X0", "I"},
        {"Y0"},
        "",
        attrs);

    // Second Gather op
    builder.AddNode(
        "gather1",
        "Gather",
        {"X1", "I"},
        {"Y1"},
        "",
        attrs);

    // Make outputs
    builder.MakeOutput("Y0");
    builder.MakeOutput("Y1");
  };
}

template <typename QuantType, typename IndicesType>
GetTestQDQModelFn<QuantType> BuildQDQTwoGatherSharedIndicesTestCase(
    const TestInputDef<float>& input_def0,
    const TestInputDef<float>& input_def1,
    const TestInputDef<IndicesType>& indices_def,
    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
    bool use_contrib_qdq = false) {
  return [input_def0, input_def1, indices_def, attrs, use_contrib_qdq](
             ModelTestBuilder& builder,
             std::vector<QuantParams<QuantType>>& output_qparams) {
    builder.graph_->set_name("qdq_two_gather_shared_indices_graph");

    // input0 (fp32) -> Q -> DQ ->
    MakeTestInput(builder, "X0", input_def0);
    QuantParams<QuantType> input0_qparams = GetTestInputQuantParams<QuantType>(input_def0);
    const std::string x0_qdq = AddQDQNodePair<QuantType>(builder, "qdq_x0", "X0",
                                                         input0_qparams.scale, input0_qparams.zero_point, use_contrib_qdq);

    // input1 (fp32) -> Q -> DQ ->
    MakeTestInput(builder, "X1", input_def1);
    QuantParams<QuantType> input1_qparams = GetTestInputQuantParams<QuantType>(input_def1);
    const std::string x1_qdq = AddQDQNodePair<QuantType>(builder, "qdq_x1", "X1",
                                                         input1_qparams.scale, input1_qparams.zero_point, use_contrib_qdq);

    // indices input
    MakeTestInput(builder, "I", indices_def);

    // First Gather op
    builder.AddNode(
        "gather0",
        "Gather",
        {x0_qdq, "I"},
        {"Y0"},
        "",
        attrs);

    // Second Gather op
    builder.AddNode(
        "gather1",
        "Gather",
        {x1_qdq, "I"},
        {"Y1"},
        "",
        attrs);

    // NOTE: Input and output quantization parameters must be equal for Gather.
    output_qparams[0] = input0_qparams;  // Overwrite!
    output_qparams[1] = input1_qparams;  // Overwrite!

    // Y0 -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
        builder, "qdq_out0", "Y0", output_qparams[0].scale,
        output_qparams[0].zero_point, use_contrib_qdq);

    // Y1 -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
        builder, "qdq_out1", "Y1", output_qparams[1].scale,
        output_qparams[1].zero_point, use_contrib_qdq);
  };
}

// Test the accuracy of a QDQ Gather model on QNN EP. Checks if the QDQ model on QNN EP as accurate as the QDQ model on CPU EP
// (compared to float32 model).
template <typename QuantType, typename IndicesType>
static void RunQDQGatherOpTest(const TestInputDef<float>& input_def,
                               const TestInputDef<IndicesType>& indices_def,
                               const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                               int opset,
                               ExpectedEPNodeAssignment expected_ep_assignment,
                               bool use_contrib_qdq = false) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  auto f32_model_builder = BuildOpTestCase<float, IndicesType>("Gather_node", "Gather", {input_def}, {indices_def}, attrs);
  auto qdq_model_builder = BuildQDQGatherTestCase<QuantType, IndicesType>(input_def, indices_def, attrs,
                                                                          use_contrib_qdq);

  TestQDQModelAccuracy<QuantType>(f32_model_builder,
                                  qdq_model_builder,
                                  provider_options,
                                  opset,
                                  expected_ep_assignment);
}

template <typename QuantType, typename IndicesType>
static void RunQDQTwoGatherSharedIndicesOpTest(const TestInputDef<float>& input_def0,
                                               const TestInputDef<float>& input_def1,
                                               const TestInputDef<IndicesType>& indices_def,
                                               const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                               int opset,
                                               ExpectedEPNodeAssignment expected_ep_assignment,
                                               bool use_contrib_qdq = false) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  auto f32_model_builder = BuildTwoGatherSharedIndicesTestCase<QuantType, IndicesType>(
      input_def0, input_def1, indices_def, attrs);
  auto qdq_model_builder = BuildQDQTwoGatherSharedIndicesTestCase<QuantType, IndicesType>(
      input_def0, input_def1, indices_def, attrs, use_contrib_qdq);

  TestQDQModelAccuracy<QuantType>(f32_model_builder,
                                  qdq_model_builder,
                                  provider_options,
                                  opset,
                                  expected_ep_assignment);
}

// Test creates a DQ -> Gather -> Q -> DQ graph, and checks that all
// nodes are supported by the QNN EP, and that the inference results are as accurate as CPU EP.
//
// Static int64 indices with default axis.
TEST_F(QnnHTPBackendTests, GatherOp_IndicesStaticInt64_Axis0) {
  RunQDQGatherOpTest<uint8_t, int64_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                                       TestInputDef<int64_t>({2, 2}, true, {0, 1, 1, 2}),
                                       {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                       13,
                                       ExpectedEPNodeAssignment::All);
}

// Test 16-bit QDQ Gather with static int64 indices with default axis.
TEST_F(QnnHTPBackendTests, GatherOp_U16_IndicesStaticInt64_Axis0) {
  RunQDQGatherOpTest<uint16_t, int64_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                                        TestInputDef<int64_t>({2, 2}, true, {0, 1, 1, 2}),
                                        {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                        13,
                                        ExpectedEPNodeAssignment::All,
                                        true);  // Use 'com.microsoft' Q/DQ ops
}

// Tests that dynamic int64 indices are supported on HTP backend if the indices are a graph input.
// QNN SDK 2.23 added support for Cast from int64 to int32.
TEST_F(QnnHTPBackendTests, GatherOp_IndicesDynamicInt64_Axis0) {
  RunQDQGatherOpTest<uint8_t, int64_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                                       TestInputDef<int64_t>({2, 2}, false, {0, 1, 1, 2}),
                                       {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                       13,
                                       ExpectedEPNodeAssignment::All);
}

// Test creates a DQ -> Gather -> Q -> DQ graph, and checks that all
// nodes are supported by the QNN EP, and that the inference results are as accurate as CPU EP.
//
// Static int32 indices with default axis.
TEST_F(QnnHTPBackendTests, GatherOp_IndicesStaticInt32_Axis0) {
  RunQDQGatherOpTest<uint8_t, int32_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                                       TestInputDef<int32_t>({2, 2}, true, {0, 1, 1, 2}),
                                       {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                       13,
                                       ExpectedEPNodeAssignment::All);
}

// negative indices
TEST_F(QnnHTPBackendTests, GatherOp_IndicesStaticInt32_NegativeIndices) {
  RunQDQGatherOpTest<uint8_t, int32_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                                       TestInputDef<int32_t>({2, 2}, true, {-1, 1, 1, 2}),
                                       {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                       13,
                                       ExpectedEPNodeAssignment::All);
}

// Two Gather ops with shared static negative indices on axis 0 and different input sizes.
TEST_F(QnnHTPBackendTests, GatherOp_SharedStaticNegIndices_TwoInputs_Axis0) {
  const std::vector<int64_t> input0_shape{3, 2};
  const std::vector<int64_t> input1_shape{4, 2};
  const std::vector<float> input0_data = GetSequentialFloatData(input0_shape, 1.0f, 1.0f);
  const std::vector<float> input1_data = GetSequentialFloatData(input1_shape, 10.0f, 1.0f);

  RunQDQTwoGatherSharedIndicesOpTest<uint8_t, int32_t>(
      TestInputDef<float>(input0_shape, false, input0_data),
      TestInputDef<float>(input1_shape, false, input1_data),
      TestInputDef<int32_t>({2, 2}, true, {-1, 0, 1, 2}),
      {test::MakeAttribute("axis", static_cast<int64_t>(0))},
      13,
      ExpectedEPNodeAssignment::All);
}

// Test creates a DQ -> Gather -> Q -> DQ graph, and checks that all
// nodes are supported by the QNN EP, and that the inference results are as accurate as CPU EP.
//
// Dynamic int32 indices with default axis.
TEST_F(QnnHTPBackendTests, GatherOp_IndicesDynamicInt32_Axis0) {
  RunQDQGatherOpTest<uint8_t, int32_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                                       TestInputDef<int32_t>({2, 2}, false, {0, 1, 1, 2}),
                                       {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                                       13,
                                       ExpectedEPNodeAssignment::All);
}

// disabled for QNN 2.28.0.241029 failed for accuracy validation
// Also fails on QNN 2.28.2.
// qdq@QNN_EP val: 3.6094117164611816 (err: 1.3094117641448975, err/output_range: 22.19342041015625%)
// qdq@CPU_EP val: 2.2905881404876709 (err: 0.0094118118286132812, err/output_range: 0.15952222049236298%)
// abs(qdq@QNN_EP - qdq@CPU_EP) / output_range = 22.033897399902344%
// Test creates a DQ -> Gather -> Q -> DQ graph, and checks that all
// nodes are supported by the QNN EP, and that the inference results are as accurate as CPU EP.
//
// Static int32 indices with axis = 1
// Issue fixed in 2.30
TEST_F(QnnHTPBackendTests, GatherOp_IndicesStaticInt32_Axis1) {
  RunQDQGatherOpTest<uint8_t, int32_t>(TestInputDef<float>({3, 3}, false, {1.0f, 1.2f, 1.9f, 2.3f, 3.4f, 3.9f, 4.5f, 5.7f, 5.9f}),
                                       TestInputDef<int32_t>({1, 2}, true, {0, 2}),
                                       {test::MakeAttribute("axis", static_cast<int64_t>(1))},
                                       13,
                                       ExpectedEPNodeAssignment::All);
}

// Runs a non-QDQ model on HTP and compares output to CPU EP.
template <typename InputType1 = float, typename InputType2 = float>
static void RunOpTest(const std::string& op_type,
                      const TestInputDef<InputType1>& input_def_1,
                      const TestInputDef<InputType2>& input_defs_2,
                      const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                      int opset_version,
                      ExpectedEPNodeAssignment expected_ep_assignment,
                      const std::string& op_domain = kOnnxDomain,
                      float fp32_abs_err = 1e-3f) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  // Runs model with a Q/DQ binary op and compares the outputs of the CPU and QNN EPs.
  RunQnnModelTest(BuildOpTestCase<InputType1, InputType2>(op_type + "_node", op_type, {input_def_1}, {input_defs_2}, attrs, op_domain),
                  provider_options,
                  opset_version,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(fp32_abs_err)});
}

// Integration coverage for fallback when an otherwise in-range ONNX index cannot be
// represented by QNN's int32 indices tensor. The helper's truncation regression is
// guarded directly by QnnUnit_NormalizeIndicesTest.
TEST_F(QnnHTPBackendTests, GatherOp_StaticInt64IndexExceedsInt32) {
  RunOpTest<float, int64_t>("Gather",
                            TestInputDef<float>({2147483649LL, 0}, false, {}),
                            TestInputDef<int64_t>({1}, true, {2147483648LL}),
                            {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                            13,
                            ExpectedEPNodeAssignment::None);
}

// Non-QDQ model, Gather with static input and dynamic int64 indices
// Fails with QNN SDK 2.35.0:
// Failed to finalize QNN graph. Error code: 1002
TEST_F(QnnHTPBackendTests, DISABLED_GatherOp_IndicesStaticInt64) {
  RunOpTest<float, int64_t>("Gather",
                            TestInputDef<float>({3, 2}, true, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.7f}),
                            TestInputDef<int64_t>({2, 2}, false, {0, 1, 1, 2}),
                            {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                            13,
                            ExpectedEPNodeAssignment::All);
}

// Test that int64 Gather runs on HTP backend.
TEST_F(QnnHTPBackendTests, GatherOp_InputIndicesInt64) {
  RunOpTest<int64_t, int64_t>("Gather",
                              TestInputDef<int64_t>({3, 2}, false, {1, 2, 3, 4, 5, 6}),
                              TestInputDef<int64_t>({2, 2}, true, {0, 1, 1, 2}),
                              {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                              13,
                              ExpectedEPNodeAssignment::All);
}

// Test that bool Gather runs on HTP backend with bool input/output.
TEST_F(QnnHTPBackendTests, GatherOp_BoolInputOutput) {
  RunOpTest<bool, int32_t>("Gather",
                           TestInputDef<bool>({3, 2}, false, {true, false, true, false, false, true}),
                           TestInputDef<int32_t>({2, 2}, true, {0, 1, 1, 2}),
                           {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                           13,
                           ExpectedEPNodeAssignment::All);
}

// Test that a raw (unquantized, no QDQ nodes) UINT8 `data` initializer runs on HTP. Models that
// store a lookup table as raw bytes and dequantize manually downstream (e.g.
// Gather -> Cast(float) -> Mul(scale) -> Add(bias)) hit this path.
// Indices are a dynamic graph input so the Gather node isn't constant-folded away before
// reaching the QNN EP.
TEST_F(QnnHTPBackendTests, GatherOp_RawUint8DataInput) {
  RunOpTest<uint8_t, int32_t>("Gather",
                              TestInputDef<uint8_t>({3, 2}, true, {10, 20, 30, 40, 50, 60}),
                              TestInputDef<int32_t>({2, 2}, false, {0, 1, 1, 2}),
                              {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                              13,
                              ExpectedEPNodeAssignment::All);
}

// Same as above, but with a dynamic (non-initializer) UINT8 `data` input.
TEST_F(QnnHTPBackendTests, GatherOp_RawUint8DataInput_Dynamic) {
  RunOpTest<uint8_t, int32_t>("Gather",
                              TestInputDef<uint8_t>({3, 2}, false, {10, 20, 30, 40, 50, 60}),
                              TestInputDef<int32_t>({2, 2}, false, {0, 1, 1, 2}),
                              {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                              13,
                              ExpectedEPNodeAssignment::All);
}

// Same as GatherOp_RawUint8DataInput, but with a raw INT8 `data` initializer that includes
// negative values, to confirm the identity re-tag preserves sign.
TEST_F(QnnHTPBackendTests, GatherOp_RawInt8DataInput_NegativeValues) {
  RunOpTest<int8_t, int32_t>("Gather",
                             TestInputDef<int8_t>({3, 2}, true, {-10, 20, -30, 40, -50, 60}),
                             TestInputDef<int32_t>({2, 2}, false, {0, 1, 1, 2}),
                             {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                             13,
                             ExpectedEPNodeAssignment::All);
}

// Same as GatherOp_RawUint8DataInput, but with a raw UINT16 `data` initializer.
TEST_F(QnnHTPBackendTests, GatherOp_RawUint16DataInput) {
  RunOpTest<uint16_t, int32_t>("Gather",
                               TestInputDef<uint16_t>({3, 2}, true, {1000, 2000, 3000, 4000, 5000, 6000}),
                               TestInputDef<int32_t>({2, 2}, false, {0, 1, 1, 2}),
                               {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                               13,
                               ExpectedEPNodeAssignment::All);
}

// Same as GatherOp_RawInt8DataInput_NegativeValues, but with a raw INT16 `data` initializer that
// includes negative values.
TEST_F(QnnHTPBackendTests, GatherOp_RawInt16DataInput_NegativeValues) {
  RunOpTest<int16_t, int32_t>("Gather",
                              TestInputDef<int16_t>({3, 2}, true, {-1000, 2000, -3000, 4000, -5000, 6000}),
                              TestInputDef<int32_t>({2, 2}, false, {0, 1, 1, 2}),
                              {test::MakeAttribute("axis", static_cast<int64_t>(0))},
                              13,
                              ExpectedEPNodeAssignment::All);
}

// Two Gather nodes share the same raw (unquantized) UINT8 `data` initializer. Exercises the
// IsQnnTensorWrapperExist reuse path in ProcessRawNarrowIntDataInput (gather_op_builder.cc),
// which skips re-adding the tensor wrapper for the second consumer.
TEST_F(QnnHTPBackendTests, GatherOp_RawUint8DataInput_SharedAcrossTwoGathers) {
  auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInitializer<uint8_t>("data", {3, 2}, {10, 20, 30, 40, 50, 60});
    builder.MakeInput<int32_t>("indices0", {2, 2}, {0, 1, 1, 2});
    builder.MakeInput<int32_t>("indices1", {1, 2}, {2, 0});

    builder.AddNode("gather0", "Gather", {"data", "indices0"}, {"Y0"}, kOnnxDomain,
                    {test::MakeAttribute("axis", static_cast<int64_t>(0))});
    builder.AddNode("gather1", "Gather", {"data", "indices1"}, {"Y1"}, kOnnxDomain,
                    {test::MakeAttribute("axis", static_cast<int64_t>(0))});
    builder.MakeOutput("Y0");
    builder.MakeOutput("Y1");
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  RunQnnModelTest(build_model, provider_options, 13, EPVerificationParams{ExpectedEPNodeAssignment::All});
}

// Test the accuracy of a QDQ GatherND model on QNN EP. Checks if the QDQ model on QNN EP is as accurate as the QDQ model on CPU EP.
template <typename QuantType, typename IndicesType>
static void RunQDQGatherNDOpTest(const TestInputDef<float>& input_def,
                                 const TestInputDef<IndicesType>& indices_def,
                                 const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                 int opset,
                                 ExpectedEPNodeAssignment expected_ep_assignment,
                                 bool use_contrib_qdq = false) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  auto f32_model_builder = BuildOpTestCase<float, IndicesType>("GatherND_node", "GatherND", {input_def}, {indices_def}, attrs);
  auto qdq_model_builder = BuildQDQGatherNdTestCase<QuantType, IndicesType>(input_def, indices_def, attrs,
                                                                            use_contrib_qdq);

  TestQDQModelAccuracy<QuantType>(f32_model_builder,
                                  qdq_model_builder,
                                  provider_options,
                                  opset,
                                  expected_ep_assignment);
}

template <typename QuantType>
static void RunSingleAxisGatherNdLoweringTest() {
  struct TestCase {
    std::vector<int64_t> indices_shape;
    bool is_initializer;
    std::vector<int64_t> indices;
    size_t reshape_count;
  };
  const std::vector<TestCase> test_cases{
      {{3, 1}, true, {2, -2, 2}, 0},
      {{3, 1}, false, {2, 1, 2}, 1},
      {{2, 2, 1}, true, {2, 1, 0, 2}, 0},
      {{2, 2, 1}, false, {2, 1, 0, 2}, 1},
      {{1}, true, {-1}, 1},
      {{1}, false, {2}, 1},
  };
  for (size_t i = 0; i < test_cases.size(); ++i) {
    SCOPED_TRACE(i);
    const TestCase& test_case = test_cases[i];
    const auto graph_dir = std::filesystem::temp_directory_path() /
                           ("GatherNdSingleAxis_" + std::to_string(sizeof(QuantType)) + "_" + std::to_string(i));
    std::filesystem::remove_all(graph_dir);
    ASSERT_TRUE(std::filesystem::create_directories(graph_dir));
    auto cleanup = gsl::finally([&graph_dir]() { std::filesystem::remove_all(graph_dir); });

    const TestInputDef<float> data({3, 2, 2}, false,
                                   {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
                                    6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f});
    const TestInputDef<int64_t> indices(test_case.indices_shape, test_case.is_initializer, test_case.indices);
    ProviderOptions options;
    options["backend_type"] = "htp";
    options["offload_graph_io_quantization"] = "0";
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = graph_dir.string();
    TestQDQModelAccuracy<QuantType>(
        BuildOpTestCase<float, int64_t>("gathernd", "GatherND", {data}, {indices}, {}),
        BuildQDQGatherNdTestCase<QuantType, int64_t>(data, indices, {}),
        options, sizeof(QuantType) == 1 ? 13 : 21, ExpectedEPNodeAssignment::All);
    if (::testing::Test::IsSkipped()) {
      return;
    }
    AssertOpInQnnGraph(graph_dir, "Gather", 1);
    AssertOpInQnnGraph(graph_dir, "GatherNd", 0);
    AssertOpInQnnGraph(graph_dir, "Reshape", test_case.reshape_count);
    AssertOpInQnnGraph(graph_dir, "Quantize", 1);
    AssertOpInQnnGraph(graph_dir, "Dequantize", 1);
    const auto data_type = sizeof(QuantType) == 1 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16;
    AssertOpInputInQnnGraph(graph_dir, "Gather", 0, data_type);
    AssertOpInputInQnnGraph(graph_dir, "Gather", 1, QNN_DATATYPE_INT_32);
    AssertOpOutputInQnnGraph(graph_dir, "Gather", data_type);
  }
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisU8LowersToGather) {
  RunSingleAxisGatherNdLoweringTest<uint8_t>();
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisU16LowersToGather) {
  RunSingleAxisGatherNdLoweringTest<uint16_t>();
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisBoolData) {
  RunOpTest<bool, int64_t>(
      "GatherND", TestInputDef<bool>({3, 2}, false, {false, true, true, false, false, true}),
      TestInputDef<int64_t>({3, 1}, true, {2, -2, 2}), {}, 13, ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisInt64Data) {
  RunOpTest<int64_t, int64_t>(
      "GatherND", TestInputDef<int64_t>({3, 2}, false, {0, 1, 2, 3, 4, 5}),
      TestInputDef<int64_t>({2, 1}, false, {2, 0}), {}, 13, ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisScalarOutputFallsBack) {
  RunQDQGatherNDOpTest<uint8_t, int64_t>(
      TestInputDef<float>({3}, false, {1.0f, 2.0f, 3.0f}),
      TestInputDef<int64_t>({1}, true, {-1}), {}, 13, ExpectedEPNodeAssignment::None);
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisSharedNegativeIndices) {
  const auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("data_a", {2, 2}, {0.0f, 1.0f, 2.0f, 3.0f});
    builder.MakeInput<float>("data_b", {3, 2}, {4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
    builder.MakeInitializer<int64_t>("indices", {2, 1}, {-1, 0});
    builder.AddNode("gathernd_a", "GatherND", {"data_a", "indices"}, {"output_a"});
    builder.AddNode("gathernd_b", "GatherND", {"data_b", "indices"}, {"output_b"});
    builder.MakeOutput("output_a");
    builder.MakeOutput("output_b");
  };
  RunQnnModelTest(build_model, {{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.0f)});
}

TEST_F(QnnHTPBackendTests, GatherNDSingleAxisQuantizedDataSharedIndices) {
  for (const bool use_negative_indices : {false, true}) {
    SCOPED_TRACE(use_negative_indices);
    const auto build_model = [use_negative_indices](ModelTestBuilder& builder) {
      builder.MakeInput<float>("data_a", {2, 2}, {0.0f, 1.0f, 2.0f, 3.0f});
      builder.MakeInput<float>("data_b", {3, 2}, {4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
      builder.MakeInitializer<int64_t>("indices", {2, 1}, {use_negative_indices ? -1 : 1, 0});
      const auto a = AddQDQNodePair<uint8_t>(builder, "qdq_a", "data_a", 0.125f, 0);
      const auto b = AddQDQNodePair<uint8_t>(builder, "qdq_b", "data_b", 0.125f, 0);
      builder.AddNode("gathernd_a", "GatherND", {a, "indices"}, {"output_a"});
      builder.AddNode("gathernd_b", "GatherND", {b, "indices"}, {"output_b"});
      AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out_a", "output_a", 0.125f, 0);
      AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out_b", "output_b", 0.125f, 0);
    };
    RunQnnModelTest(build_model, {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}}, 13,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(0.0f)});
  }
}

// Non-QDQ model, GatherND with static input and dynamic int64 indices
TEST_F(QnnHTPBackendTests, GatherNDOp_IndicesDynamicInt64) {
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({2, 2, 2}, true,  // Static input
                          {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}),
      TestInputDef<int64_t>({2, 2}, false,
                            {0, 0, 1, 1}),
      {},  // No attributes for GatherND
      13,  // Opset version
      ExpectedEPNodeAssignment::All);
}

// Test that ordinary-rank bool GatherND runs on HTP without the high-rank indices reshape.
TEST_F(QnnHTPBackendTests, GatherNDOp_BoolInputOutput_OrdinaryRank) {
  RunOpTest<bool, int64_t>(
      "GatherND",
      TestInputDef<bool>({1, 4}, false,
                         {false, true, false, true}),
      TestInputDef<int64_t>({2, 2}, true,
                            {0, 0, 0, 3}),
      {},  // No attributes for GatherND
      13,  // Opset version
      ExpectedEPNodeAssignment::All);
}

// Test the high-rank indices reshape independently of bool casting, with dynamic indices.
TEST_F(QnnHTPBackendTests, GatherNDOp_HighRankIndicesDynamic) {
  auto build_model = [](ModelTestBuilder& builder) {
    builder.MakeInitializer<float>("data", {1, 4}, {0.0f, 1.0f, 2.0f, 3.0f});
    builder.MakeInput<int64_t>("indices_flat", {2, 2}, {0, 0, 0, 3});
    builder.MakeInitializer<int64_t>("indices_shape", {5}, {1, 1, 1, 2, 2});
    builder.AddNode("indices_reshape", "Reshape", {"indices_flat", "indices_shape"}, {"indices"});
    builder.AddNode("gathernd", "GatherND", {"data", "indices"}, {"output"});
    builder.MakeOutput("output");
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  RunQnnModelTest(build_model, provider_options, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-3f)});
}

// Test the interaction between bool casting and the high-rank indices reshape.
TEST_F(QnnHTPBackendTests, GatherNDOp_BoolInputOutput_HighRankIndices) {
  RunOpTest<bool, int64_t>(
      "GatherND",
      TestInputDef<bool>({1, 4}, false,
                         {false, true, false, true}),
      TestInputDef<int64_t>({1, 1, 1, 2, 2}, true,
                            {0, 0, 0, 3}),
      {},  // No attributes for GatherND
      13,  // Opset version
      ExpectedEPNodeAssignment::All);
}

// Exercises the INT64 graph-output cast after restoring the ONNX shape for high-rank indices.
TEST_F(QnnHTPBackendTests, GatherNDOp_Int64InputOutput_HighRankIndices) {
  RunOpTest<int64_t, int64_t>(
      "GatherND",
      TestInputDef<int64_t>({1, 4}, false,
                            {0, 1, 2, 3}),
      TestInputDef<int64_t>({1, 1, 1, 2, 2}, true,
                            {0, 0, 0, 3}),
      {},  // No attributes for GatherND
      13,  // Opset version
      ExpectedEPNodeAssignment::All);
}

// Flattening indices[:-1] is not semantics-preserving when batch_dims is non-zero. Verify that
// high-rank indices with batch_dims > 0 remain on CPU instead of using the HTP reshape workaround.
TEST_F(QnnHTPBackendTests, GatherNDOp_HighRankIndices_BatchDims1_FallsBack) {
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({1, 4}, false,
                          {0.0f, 1.0f, 2.0f, 3.0f}),
      TestInputDef<int64_t>({1, 1, 1, 2, 1}, false,
                            {0, 3}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,  // Opset version
      ExpectedEPNodeAssignment::None);
}

// BOOL data is cast to UINT8 on HTP. Verify that this cast does not let high-rank indices with
// batch_dims > 0 pass op validation and fail later during QNN graph finalization.
TEST_F(QnnHTPBackendTests, GatherNDOp_BoolInputOutput_HighRankIndices_BatchDims1_FallsBack) {
  RunOpTest<bool, int64_t>(
      "GatherND",
      TestInputDef<bool>({1, 4}, false,
                         {false, true, false, true}),
      TestInputDef<int64_t>({1, 1, 1, 2, 1}, false,
                            {0, 3}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,  // Opset version
      ExpectedEPNodeAssignment::None);
}

// Static negative int64 indices with negative values and batch_dims = 0
TEST_F(QnnHTPBackendTests, GatherNDOp_Negative_IndicesInt64_BatchDims0) {
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({2, 2, 2}, true,  // Static input
                          {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}),
      TestInputDef<int64_t>({2, 2}, true,  // Static -ve indices with negative values
                            {-1, -1, 0, 0}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(0))},  // Attribute for batch_dims
      13,                                                            // Opset version
      ExpectedEPNodeAssignment::All);
}

// Static int64 indices with batch_dims = 0
TEST_F(QnnHTPBackendTests, GatherNDOp_QDQ_IndicesStaticInt64_BatchDims0) {
  RunQDQGatherNDOpTest<uint8_t, int64_t>(
      TestInputDef<float>({2, 2, 2}, false, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}),
      TestInputDef<int64_t>({2, 2}, true, {0, 0, 1, 1}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(0))},
      13,
      ExpectedEPNodeAssignment::All);
}

// Dynamic int64 indices with batch_dims = 0
TEST_F(QnnHTPBackendTests, GatherNDOp_QDQ_IndicesDynamicInt64_BatchDims0) {
  RunQDQGatherNDOpTest<uint8_t, int64_t>(
      TestInputDef<float>({2, 2, 2}, false, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}),
      TestInputDef<int64_t>({2, 2}, false, {0, 0, 1, 1}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(0))},
      13,
      ExpectedEPNodeAssignment::All);
}

// batch_dims > 0: the ONNX output shape is indices[:-1] ++ data[batch_dims + k:]. The batch dims are already
// part of indices[:-1]; the EP used to count them twice and produced a rank-too-high QNN output shape that HTP
// rejected (QNN error 3110).
TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims1_SingleBatch) {
  // data [1, 550, 4], indices [1, 100, 1] -> output [1, 100, 4]
  std::vector<float> data(550 * 4);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i) * 0.01f;
  std::vector<int64_t> indices(100);
  for (size_t i = 0; i < indices.size(); ++i) indices[i] = static_cast<int64_t>((i * 7) % 550);
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({1, 550, 4}, false, data),
      TestInputDef<int64_t>({1, 100, 1}, true, indices),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,
      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims1_MultiBatch) {
  // data [3, 4, 5], indices [3, 2, 1] -> output [3, 2, 5]
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({3, 4, 5}, false, GetSequentialFloatData({3, 4, 5}, 0.0f, 1.0f)),
      TestInputDef<int64_t>({3, 2, 1}, false, {0, 3, 1, 2, 3, 0}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,
      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims1_IndexTupleSize2) {
  // data [3, 4, 6, 5], indices [3, 2, 2] -> output [3, 2, 5]
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({3, 4, 6, 5}, false, GetSequentialFloatData({3, 4, 6, 5}, 0.0f, 1.0f)),
      TestInputDef<int64_t>({3, 2, 2}, false, {0, 5, 3, 1, 2, 4, 1, 0, 3, 2, 0, 3}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,
      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims2) {
  // data [2, 3, 4, 5], indices [2, 3, 2, 1] -> output [2, 3, 2, 5]
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({2, 3, 4, 5}, false, GetSequentialFloatData({2, 3, 4, 5}, 0.0f, 1.0f)),
      TestInputDef<int64_t>({2, 3, 2, 1}, false, {0, 3, 1, 2, 3, 0, 2, 2, 1, 1, 0, 3}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(2))},
      13,
      ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, GatherNDOp_QDQ_BatchDims1) {
  RunQDQGatherNDOpTest<uint8_t, int64_t>(
      TestInputDef<float>({3, 4, 5}, false, GetSequentialFloatData({3, 4, 5}, 0.0f, 0.1f)),
      TestInputDef<int64_t>({3, 2, 1}, false, {0, 3, 1, 2, 3, 0}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,
      ExpectedEPNodeAssignment::All);
}

// batch_dims > 0 with a scalar gathered element (batch_dims + index tuple size == data rank). HTP accepts the
// corrected output shape but returns wrong values (only the first element is correct, the rest are zeros), so
// these must stay on CPU until a workaround is validated.
TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims1_ScalarElement_FallsBack) {
  // data [1, 550], indices [1, 100, 1] -> output [1, 100]
  std::vector<float> data(550);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i) * 0.01f + 1.0f;
  std::vector<int64_t> indices(100);
  for (size_t i = 0; i < indices.size(); ++i) indices[i] = static_cast<int64_t>((i * 7) % 550);
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({1, 550}, false, data),
      TestInputDef<int64_t>({1, 100, 1}, true, indices),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,
      ExpectedEPNodeAssignment::None);
}

TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims1_ScalarElement_MultiBatch_FallsBack) {
  // data [3, 4], indices [3, 2, 1] -> output [3, 2]
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({3, 4}, false, GetSequentialFloatData({3, 4}, 1.0f, 1.0f)),
      TestInputDef<int64_t>({3, 2, 1}, true, {0, 3, 1, 2, 3, 0}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(1))},
      13,
      ExpectedEPNodeAssignment::None);
}

TEST_F(QnnHTPBackendTests, GatherNDOp_BatchDims2_ScalarElement_FallsBack) {
  // data [2, 3, 4], indices [2, 3, 2, 1] -> output [2, 3, 2]
  // (When indices carry only the batch dims, e.g. [2, 3, 1], HTP returns correct values, so an extra
  // dimension between the batch dims and the index tuple is needed to reproduce the bug.)
  RunOpTest<float, int64_t>(
      "GatherND",
      TestInputDef<float>({2, 3, 4}, false, GetSequentialFloatData({2, 3, 4}, 1.0f, 1.0f)),
      TestInputDef<int64_t>({2, 3, 2, 1}, true, {0, 3, 1, 2, 3, 0, 1, 2, 3, 0, 2, 1}),
      {test::MakeAttribute("batch_dims", static_cast<int64_t>(2))},
      13,
      ExpectedEPNodeAssignment::None);
}

// The data DQ and output Q must fold into GatherND; leaving them standalone makes HTP reject the graph on
// devices without FP16 support.
TEST_F(QnnHTPBackendTests, GatherNDQdqFoldsDataDqAndOutputQ) {
  namespace fs = std::filesystem;
  const fs::path graph_dir = fs::temp_directory_path() / "GatherNDQdqFoldsDataDqAndOutputQ";
  fs::remove_all(graph_dir);
  ASSERT_TRUE(fs::create_directories(graph_dir));
  auto cleanup = gsl::finally([&graph_dir]() { fs::remove_all(graph_dir); });

  const TestInputDef<float> input_def({2, 2, 2}, false, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
  const TestInputDef<int64_t> indices_def({2, 2}, true, {0, 0, 1, 1});
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      test::MakeAttribute("batch_dims", static_cast<int64_t>(0))};

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = graph_dir.string();

  TestQDQModelAccuracy<uint8_t>(
      BuildOpTestCase<float, int64_t>("GatherND_node", "GatherND", {input_def}, {indices_def}, attrs),
      BuildQDQGatherNdTestCase<uint8_t, int64_t>(input_def, indices_def, attrs),
      provider_options,
      /*opset=*/13,
      ExpectedEPNodeAssignment::All);

  if (::testing::Test::IsSkipped()) {
    return;
  }
  AssertOpInQnnGraph(graph_dir, "GatherNd", 1);
  // The graph input and output account for the only Quantize and Dequantize.
  AssertOpInQnnGraph(graph_dir, "Quantize", 1);
  AssertOpInQnnGraph(graph_dir, "Dequantize", 1);
}

// Two GatherND nodes share the same negative-indices initializer but consume
// `data` inputs with different shapes along the indexed columns, so the
// per-axis remap produces different bytes. Without a rename on rewrite, the
// second node would alias the first's tensor (wrong bytes for its own bounds).
TEST_F(QnnHTPBackendTests, GatherNdSharedStaticNegIndicesDifferentDataShapes) {
  auto build_model = [](ModelTestBuilder& builder) {
    // data_a shape [3, 5]: indices [[0, -1]] -> [[0, 4]].
    std::vector<float> data_a(3 * 5);
    for (size_t i = 0; i < data_a.size(); ++i) data_a[i] = static_cast<float>(i);
    builder.MakeInput<float>("data_a", {3, 5}, data_a);

    // data_b shape [3, 7]: same indices [[0, -1]] -> [[0, 6]].
    std::vector<float> data_b(3 * 7);
    for (size_t i = 0; i < data_b.size(); ++i) data_b[i] = static_cast<float>(i);
    builder.MakeInput<float>("data_b", {3, 7}, data_b);

    // Shared indices. Column 1 bounds differ (5 vs 7), so rewritten bytes differ.
    std::vector<int64_t> indices = {0, -1};
    builder.MakeInitializer<int64_t>("indices", {1, 2}, indices);

    builder.AddNode("gnd_a", "GatherND", {"data_a", "indices"}, {"Y0"}, kOnnxDomain);
    builder.AddNode("gnd_b", "GatherND", {"data_b", "indices"}, {"Y1"}, kOnnxDomain);
    builder.MakeOutput("Y0");
    builder.MakeOutput("Y1");
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif

  RunQnnModelTest(build_model, provider_options, 13, EPVerificationParams{ExpectedEPNodeAssignment::All});
}

TEST_F(QnnHTPBackendTests, GatherNDRejectsNegativeBatchDims) {
  VerifyMalformedNdIndexShapeIsRejected([](ModelTestBuilder& builder) {
    builder.MakeInput<float>("data", {2}, {1.0f, 2.0f});
    builder.MakeInitializer<int64_t>("indices", {1, 1}, {0});
    builder.AddNode("gathernd", "GatherND", {"data", "indices"}, {"Y"}, kOnnxDomain,
                    {test::MakeAttribute("batch_dims", static_cast<int64_t>(-1))});
    builder.MakeOutput("Y");
  });
}

TEST_F(QnnHTPBackendTests, GatherNDRejectsBatchDimsAtIndicesRank) {
  VerifyMalformedNdIndexShapeIsRejected([](ModelTestBuilder& builder) {
    builder.MakeInput<float>("data", {2, 2, 2},
                             {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
    builder.MakeInitializer<int64_t>("indices", {1, 1}, {0});
    builder.AddNode("gathernd", "GatherND", {"data", "indices"}, {"Y"}, kOnnxDomain,
                    {test::MakeAttribute("batch_dims", static_cast<int64_t>(2))});
    builder.MakeOutput("Y");
  });
}

// HTP supports dynamic INT64 GatherND indices. Keep this input dynamic so the
// rejection also covers the non-initializer path through ProcessGatherNDIndices.
TEST_F(QnnHTPBackendTests, GatherNDRejectsDynamicIndicesWithBatchDimsAtIndicesRank) {
  VerifyMalformedNdIndexShapeIsRejected([](ModelTestBuilder& builder) {
    builder.MakeInput<float>("data", {2, 2, 2},
                             {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
    builder.MakeInput<int64_t>("indices", {1, 1}, {0});
    builder.AddNode("gathernd", "GatherND", {"data", "indices"}, {"Y"}, kOnnxDomain,
                    {test::MakeAttribute("batch_dims", static_cast<int64_t>(2))});
    builder.MakeOutput("Y");
  });
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
}  // namespace test
}  // namespace onnxruntime

#endif
