// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <string>
#include <unordered_map>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

// Returns a function that creates a graph with a single Pad operator.
template <typename T = float>
static GetTestModelFn BuildPadTestCase(const TestInputDef<T>& data_def,
                                       const TestInputDef<int64_t>& pads_def,
                                       const TestInputDef<T>& constant_value_def,
                                       const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                       bool has_constant_value = true,
                                       int opset = 18) {
  return [data_def, pads_def, constant_value_def, attrs, has_constant_value, opset](ModelTestBuilder& builder) {
    std::vector<std::string> input_names{"data"};
    MakeTestInput(builder, "data", data_def);
    std::vector<ONNX_NAMESPACE::AttributeProto> pad_attrs{attrs};
    if (2 <= opset && opset < 11) {
      // For opsets < 11, "pads" and "value" are attrs.
      const auto& pads_data = pads_def.IsRawData()
                                  ? pads_def.GetRawData()
                                  : builder.rand_gen_.Uniform(pads_def.GetShape(),
                                                              pads_def.GetRandomDataInfo().min,
                                                              pads_def.GetRandomDataInfo().max);

      pad_attrs.push_back(test::MakeAttribute("pads", pads_data));

      if constexpr (!std::is_same_v<T, Ort::Float16_t>) {
        if (has_constant_value) {
          const auto value = constant_value_def.IsRawData()
                                 ? constant_value_def.GetRawData()[0]
                                 : builder.rand_gen_.Uniform(constant_value_def.GetShape(),
                                                             constant_value_def.GetRandomDataInfo().min,
                                                             constant_value_def.GetRandomDataInfo().max)[0];

          pad_attrs.push_back(test::MakeAttribute("value", value));
        }
      }

    } else {
      // For opsets >= 11, "pads" and "constant_value" are inputs rather than attrs.
      MakeTestInput(builder, "pads", pads_def);
      input_names.push_back("pads");
      if (has_constant_value) {
        MakeTestInput(builder, "constant_value", constant_value_def);
        input_names.push_back("constant_value");
      }
    }

    builder.MakeOutput("output");
    builder.AddNode("pad", "Pad", input_names, {"output"}, "", pad_attrs);
  };
}

// Returns a function that creates a graph with a QDQ Pad operator.
template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildPadQDQTestCase(const TestInputDef<float>& data_def,
                                                 const TestInputDef<int64_t>& pads_def,
                                                 const TestInputDef<float>& constant_value_def,
                                                 const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                 bool has_constant_value,
                                                 bool constant_value_quantized) {
  return [data_def, pads_def, constant_value_def, attrs, has_constant_value, constant_value_quantized](
             ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_qparams) {
    MakeTestInput(builder, "data", data_def);

    QuantParams<QuantType> data_qparams;
    if (has_constant_value) {
      std::vector<TestInputDef<float>> data_defs = {data_def, constant_value_def};
      data_qparams = GetTestInputsQuantParams<QuantType>(data_defs);
    } else {
      data_qparams = GetTestInputQuantParams<QuantType>(data_def);
    }

    const std::string data_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_data", "data", data_qparams.scale, data_qparams.zero_point);

    MakeTestInput(builder, "pads", pads_def);

    std::vector<std::string> input_names{data_qdq, "pads"};

    // constant_value -- QNN supports both quantized and non-quantized
    if (has_constant_value) {
      MakeTestInput(builder, "constant_value", constant_value_def);
      if (constant_value_quantized) {
        const QuantParams<QuantType> constant_value_qparams = GetTestInputQuantParams<QuantType>(constant_value_def);
        const std::string constant_value_qdq = AddQDQNodePair<QuantType>(
            builder, "qdq_constant_value", "constant_value", constant_value_qparams.scale, constant_value_qparams.zero_point);
        input_names.push_back(constant_value_qdq);
      } else {
        input_names.push_back("constant_value");
      }
    }

    // Pad output (intermediate), then QDQ to graph output
    const std::string pad_out = "pad_out";
    std::vector<std::string> output_names{pad_out};

    builder.AddNode("pad", "Pad", input_names, output_names, "", attrs);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
        builder, "qdq_out", pad_out, output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

// Runs an Pad model on the QNN CPU backend. Checks the graph node assignment, and that inference
// outputs for QNN and CPU match.
template <typename T = float>
static void RunPadOpTest(const TestInputDef<T>& data_def,
                         const TestInputDef<int64_t>& pads_def,
                         const TestInputDef<T>& constant_value_def,
                         const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                         ExpectedEPNodeAssignment expected_ep_assignment,
                         const std::string& backend_name = "cpu",
                         bool has_constant_value = true,
                         int opset = 18,
                         bool enable_fp16_precision = false,
                         float f32_abs_err = 1e-5f) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = backend_name;
  provider_options["offload_graph_io_quantization"] = "0";

  if (enable_fp16_precision) {
#if defined(_WIN32)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
#if defined(__linux__) && !defined(__aarch64__)
    provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
    provider_options["enable_htp_fp16_precision"] = "1";
  }

  RunQnnModelTest(BuildPadTestCase<T>(data_def, pads_def, constant_value_def, attrs, has_constant_value, opset),
                  provider_options,
                  opset,
                  EPVerificationParams{expected_ep_assignment, ElementwiseAbsoluteVerifier(f32_abs_err)});
}

// Runs a QDQ Pad model on the QNN HTP backend. Checks the graph node assignment, and that inference
// outputs for QNN and CPU match.
template <typename QuantType>
static void RunQDQPadOpTest(const TestInputDef<float>& data_def,
                            const TestInputDef<int64_t>& pads_def,
                            const TestInputDef<float>& constant_value_def,
                            const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                            ExpectedEPNodeAssignment expected_ep_assignment,
                            bool has_constant_value = true,
                            bool constant_value_quantized = true,
                            int opset = 18) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  TestQDQModelAccuracy(BuildPadTestCase(data_def, pads_def, constant_value_def, attrs),
                       BuildPadQDQTestCase<QuantType>(data_def, pads_def, constant_value_def, attrs,
                                                      has_constant_value, constant_value_quantized),
                       provider_options,
                       opset,
                       expected_ep_assignment);
}

//
// CPU tests:
//

// Pad 2d
TEST_F(QnnCPUBackendTests, Pad2d) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Pad2dOpset7) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "cpu",
               true,  // has_constant_value
               7);    // opset
}

TEST_F(QnnCPUBackendTests, Pad2dNeg) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, -1, -1, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Pad2dMix) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {1, -1, -1, 1}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

// Pad 2d, pads input not initializer
TEST_F(QnnCPUBackendTests, Pad2dPadsNotIni) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, false, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::None);
}

// Pad reflect mode
// Expected: contains 12 values, where each value and its corresponding value in 16-byte object <0C-00 00-00 00-00 00-00 40-01 23-05 EC-01 00-00> are an almost-equal pair
// Actual: 16-byte object <0C-00 00-00 00-00 00-00 40-01 12-05 EC-01 00-00>, where the value pair (1.2, 0) at index #1 don't match, which is -1.2 from 1.2
// fixed by QNN 2.32
TEST_F(QnnCPUBackendTests, PadModeReflect) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "reflect")},
               ExpectedEPNodeAssignment::All,
               "cpu",
               has_constant_value);
}

TEST_F(QnnCPUBackendTests, PadModeReflectNeg) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 1, -1, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "reflect")},  // reflect mode doesn't support negative padding value.
               ExpectedEPNodeAssignment::None,
               "cpu",
               has_constant_value);
}
// Pad edge mode
TEST_F(QnnCPUBackendTests, PadModeEdge) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "edge")},
               ExpectedEPNodeAssignment::All,
               "cpu",
               has_constant_value);
}

// Pad wrap mode not supported
TEST_F(QnnCPUBackendTests, PadModeWrap) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "wrap")},
               ExpectedEPNodeAssignment::None,  // not supported
               "cpu",
               has_constant_value);
}

// Pad 4d
TEST_F(QnnCPUBackendTests, Pad4d) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2}, false,
                                   {1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f}),
               TestInputDef<int64_t>({8}, true, {0, 0, 0, 1, 0, 0, 0, 1}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Pad4dNeg) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2}, false,
                                   {1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f}),
               TestInputDef<int64_t>({8}, true, {0, 0, 0, -1, 0, 0, -1, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Pad4dMix) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2}, false,
                                   {1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f}),
               TestInputDef<int64_t>({8}, true, {1, 0, 0, -1, 0, 0, -1, 1}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

// Pad 5d supported
TEST_F(QnnCPUBackendTests, Pad5d) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2, 2}, false, GetFloatDataInRange(1.0f, 10.0f, 16)),
               TestInputDef<int64_t>({10}, true, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {5.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All);
}

// Pad 6d supported
TEST_F(QnnCPUBackendTests, Pad6d) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2, 2, 2}, false, GetFloatDataInRange(1.0f, 10.0f, 32)),
               TestInputDef<int64_t>({12}, true, {0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::None);
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
//
// HTP tests:
TEST_F(QnnHTPBackendTests, PadNoConstantValue_FP32_as_FP16) {
  bool has_constant_value_input = false;
  bool enable_fp16_precision = true;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "htp",
               has_constant_value_input,
               18,  // opset
               enable_fp16_precision,
               2e-3f);
}

// Test MLFlaot 16 Constant = 0
TEST_F(QnnHTPBackendTests, PadConstantValue_FP16_0) {
  bool has_constant_value_input = true;
  bool enable_fp16_precision = true;
  // Onnx expects data and constant have same dtype.
  auto data_def = TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f});
  auto constant_def = TestInputDef<float>({1}, true, {0.0f});
  TestInputDef<Ort::Float16_t> input_fp16_data = ConvertToFP16InputDef(data_def);
  TestInputDef<Ort::Float16_t> input_fp16_constant = ConvertToFP16InputDef(constant_def);
  RunPadOpTest<Ort::Float16_t>(input_fp16_data,
                               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                               input_fp16_constant,
                               {test::MakeAttribute("mode", "constant")},
                               ExpectedEPNodeAssignment::All,
                               "htp",
                               has_constant_value_input,
                               18,  // opset
                               enable_fp16_precision,
                               2e-3f);
}

// Verifies that a Pad node with a float16 constant_value initializer (non-zero value = 1.0)
// is correctly processed by ProcessConstantValue, which converts QNN_DATATYPE_FLOAT_16 to
// QNN_DATATYPE_FLOAT_32 before passing the scalar to QNN.
TEST_F(QnnHTPBackendTests, PadHasConstantValueFloat16) {
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["enable_htp_fp16_precision"] = "1";
#if defined(__linux__) && !defined(__aarch64__)
  provider_options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif

  auto data_def = TestInputDef<float>({1, 4, 4, 8}, false, GetFloatDataInRange(-1.0f, 1.0f, 128));
  auto constant_def = TestInputDef<float>({1}, true, {1.0f});
  auto pads_def = TestInputDef<int64_t>({8}, true, {0, 0, 0, 0, 0, 0, 1, 0});
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs = {test::MakeAttribute("mode", "constant")};

  TestFp16ModelAccuracy(
      BuildPadTestCase<float>(data_def, pads_def, constant_def, attrs),
      BuildPadTestCase<Ort::Float16_t>(ConvertToFP16InputDef(data_def), pads_def,
                                       ConvertToFP16InputDef(constant_def), attrs),
      provider_options, 18, ExpectedEPNodeAssignment::All, 0.004f);
}

// Test MLFloat16 Constant = 1
// FP16 constant_value is now converted to FP32 inside ProcessConstantValue, so HTP can execute this.
TEST_F(QnnHTPBackendTests, PadConstantValue_FP16_1) {
  bool has_constant_value_input = true;
  bool enable_fp16_precision = true;
  // Onnx expects data and constant have same dtype.
  auto data_def = TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f});
  auto constant_def = TestInputDef<float>({1}, true, {1.0f});
  TestInputDef<Ort::Float16_t> input_fp16_data = ConvertToFP16InputDef(data_def);
  TestInputDef<Ort::Float16_t> input_fp16_constant = ConvertToFP16InputDef(constant_def);
  RunPadOpTest<Ort::Float16_t>(input_fp16_data,
                               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                               input_fp16_constant,
                               {test::MakeAttribute("mode", "constant")},
                               ExpectedEPNodeAssignment::All,
                               "htp",
                               has_constant_value_input,
                               18,  // opset
                               enable_fp16_precision,
                               2e-3f);
}

TEST_F(QnnHTPBackendTests, PadReflectMode_FP32_as_FP16) {
  bool has_constant_value_input = true;
  bool enable_fp16_precision = true;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "reflect")},
               ExpectedEPNodeAssignment::All,
               "htp",
               has_constant_value_input,
               18,  // opset
               enable_fp16_precision,
               2e-3f);
}

// Since QAIRT 2.35, default float precision on QNN HTP became FP16.
// Converting FP32 -> FP16 -> FP32 may introduce minor accuracy loss.
// For example, a value of 8.00300312 could become 8.00000095 after the conversion.
// The expected difference is approximately 0.00300217, so the tolerance is adjusted to 4e-3f.
TEST_F(QnnHTPBackendTests, PadReflectMode_FP32_as_FP16_big_data) {
  bool has_constant_value_input = true;
  bool enable_fp16_precision = true;
  RunPadOpTest(TestInputDef<float>({1, 4, 512, 512}, false, GetFloatDataInRange(1.0f, 10.0f, 4 * 512 * 512)),
               TestInputDef<int64_t>({8}, true, {0, 0, 3, 3, 0, 0, 3, 3}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "reflect")},
               ExpectedEPNodeAssignment::All,
               "htp",
               has_constant_value_input,
               18,  // opset
               enable_fp16_precision,
               4e-3f);
}

TEST_F(QnnHTPBackendTests, PadNoConstantNegValue_FP32_as_FP16) {
  bool has_constant_value_input = false;
  bool enable_fp16_precision = true;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, -1, -1, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "htp",
               has_constant_value_input,
               18,  // opset
               enable_fp16_precision,
               2e-3f);
}

TEST_F(QnnHTPBackendTests, PadNoConstantMixValue_FP32_as_FP16) {
  bool has_constant_value_input = false;
  bool enable_fp16_precision = true;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {1, -1, -1, 1}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "htp",
               has_constant_value_input,
               18,  // opset
               enable_fp16_precision,
               2e-3f);
}

TEST_F(QnnHTPBackendTests, Pad_Noop_FP32_as_FP16) {
  bool has_constant_value_input = false;
  bool enable_fp16_precision = true;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 0, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "htp",
               has_constant_value_input,
               18,  // opset
               enable_fp16_precision,
               2e-3f);
}

//
// QDQ Pad
TEST_F(QnnHTPBackendTests, PadNoConstantValue) {
  bool has_constant_value_input = false;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

TEST_F(QnnHTPBackendTests, PadNoConstantNegValue) {
  bool has_constant_value_input = false;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, -1, -1, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

TEST_F(QnnHTPBackendTests, PadNoConstantMixValue) {
  bool has_constant_value_input = false;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {1, -1, -1, 1}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

TEST_F(QnnHTPBackendTests, PadHasConstantValueNonQuantized) {
  bool has_constant_value_input = true;
  bool constant_value_quantized = false;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input,
                           constant_value_quantized);
}

TEST_F(QnnHTPBackendTests, PadHasConstantValueQuantized) {
  bool has_constant_value_input = true;
  bool constant_value_quantized = true;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input,
                           constant_value_quantized);
}

TEST_F(QnnHTPBackendTests, PadReflectMode) {
  bool has_constant_value_input = true;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 1, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "reflect")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

TEST_F(QnnHTPBackendTests, PadReflectModeNeg) {
  bool has_constant_value_input = true;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, -1, -1, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "reflect")},
                           ExpectedEPNodeAssignment::None,  // reflect mode doesn't support negative padding value.
                           has_constant_value_input);
}

// Pad amount should not be greater than shape(input[0])[i] - 1
// Disabled: ORT v1.26.0 (microsoft/onnxruntime#27652) added strict reflect-pad
// bounds in the CPU kernel, causing the FP32 baseline in TestQDQModelAccuracy
// to throw before QNN's rejection can be verified.
// TODO: [AISW-183490]
TEST_F(QnnHTPBackendTests, DISABLED_PadReflectModeOutOfRangePadAmount) {
  bool has_constant_value_input = true;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "reflect")},
                           ExpectedEPNodeAssignment::None,
                           has_constant_value_input);
}

TEST_F(QnnHTPBackendTests, Pad4dReflectMode) {
  bool has_constant_value_input = true;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2}, false,
                                               {1.0f, 2.0f,
                                                3.0f, 4.0f,
                                                5.0f, 6.0f,
                                                7.0f, 8.0f}),
                           TestInputDef<int64_t>({8}, true, {0, 1, 1, 1, 0, 1, 1, 1}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "reflect")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

TEST_F(QnnHTPBackendTests, PadEdgeMode) {
  bool has_constant_value_input = true;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "edge")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

// wrap mode not supported
TEST_F(QnnHTPBackendTests, PadWrapMode) {
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "wrap")},
                           ExpectedEPNodeAssignment::None);
}

TEST_F(QnnHTPBackendTests, Pad4d) {
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2}, false,
                                               {1.0f, 2.0f,
                                                3.0f, 4.0f,
                                                5.0f, 6.0f,
                                                7.0f, 8.0f}),
                           TestInputDef<int64_t>({8}, true, {0, 0, 0, 1, 0, 0, 0, 1}),
                           TestInputDef<float>({1}, true, {5.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           true);
}

TEST_F(QnnHTPBackendTests, Pad4dNeg) {
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2}, false,
                                               {1.0f, 2.0f,
                                                3.0f, 4.0f,
                                                5.0f, 6.0f,
                                                7.0f, 8.0f}),
                           TestInputDef<int64_t>({8}, true, {0, 0, 0, -1, 0, 0, -1, 0}),
                           TestInputDef<float>({1}, true, {5.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           true);
}

TEST_F(QnnHTPBackendTests, Pad4dMix) {
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2}, false,
                                               {1.0f, 2.0f,
                                                3.0f, 4.0f,
                                                5.0f, 6.0f,
                                                7.0f, 8.0f}),
                           TestInputDef<int64_t>({8}, true, {0, 1, 0, -1, 0, 1, 0, 1}),
                           TestInputDef<float>({1}, true, {5.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           true);
}

TEST_F(QnnHTPBackendTests, Pad4dOutOfRangePadConstantValue) {
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2}, false,
                                               {1.0f, 2.0f,
                                                3.0f, 4.0f,
                                                5.0f, 6.0f,
                                                7.0f, 8.0f}),
                           TestInputDef<int64_t>({8}, true, {0, 0, 0, 1, 0, 0, 0, 1}),
                           TestInputDef<float>({1}, true, {9.0f}),  // pad_constant_value out of input[0] range
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           true);
}

TEST_F(QnnHTPBackendTests, Pad4dOutOfRangePadNonQuantizedConstantValue) {
  bool has_constant_value_input = true;
  bool constant_value_quantized = false;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2}, false,
                                               {1.0f, 2.0f,
                                                3.0f, 4.0f,
                                                5.0f, 6.0f,
                                                7.0f, 8.0f}),
                           TestInputDef<int64_t>({8}, true, {0, 0, 0, 1, 0, 0, 0, 1}),
                           TestInputDef<float>({1}, true, {9.0f}),  // pad_constant_value out of input[0] range
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input,
                           constant_value_quantized);
}

TEST_F(QnnHTPBackendTests, Pad5d) {
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({1, 2, 2, 2, 2}, false, GetFloatDataInRange(1.0f, 10.0f, 16)),
                           TestInputDef<int64_t>({10}, true, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0}),
                           TestInputDef<float>({1}, true, {2.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           true);
}

TEST_F(QnnHTPBackendTests, Pad_Noop_QDQ) {
  bool has_constant_value_input = false;
  RunQDQPadOpTest<uint8_t>(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
                           TestInputDef<int64_t>({4}, true, {0, 0, 0, 0}),
                           TestInputDef<float>({1}, true, {0.0f}),
                           {test::MakeAttribute("mode", "constant")},
                           ExpectedEPNodeAssignment::All,
                           has_constant_value_input);
}

// Regression test: Pad's data input is float (no preceding DQ), but its output feeds a Q node
// directly. OrtPadNodeGroupSelector::Check() must reject this zero-DQ node group instead of
// indexing dq_nodes[0], which previously crashed with SIGSEGV.
TEST_F(QnnHTPBackendTests, PadFloatInputDirectlyToQ_NoDq) {
  GetTestModelFn model_fn = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("data", {3, 2}, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f});
    builder.MakeInitializer<int64_t>("pads", {4}, {0, 2, 0, 0});
    builder.AddNode("Pad", "Pad", {"data", "pads"}, {"pad_out"});
    builder.AddQuantizeLinearNode<uint8_t>("q", "pad_out", 0.05f, 128, "Y");
    builder.MakeOutput("Y");
  };

  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";

  RunQnnModelTest(model_fn,
                  provider_options,
                  18,  // opset
                  EPVerificationParams{ExpectedEPNodeAssignment::Some});
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

#if (defined(_M_ARM64) || defined(_M_ARM64EC))
//
// GPU tests:
//

// Pad 2d
TEST_F(QnnGPUBackendTests, Pad2d) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "gpu");
}

TEST_F(QnnGPUBackendTests, Pad2dOpset7) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "gpu",
               true,  // has_constant_value
               7);    // opset
}

TEST_F(QnnGPUBackendTests, Pad2dNeg) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, -1, -1, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "gpu");
}

TEST_F(QnnGPUBackendTests, Pad2dMix) {
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {1, -1, -1, 1}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "gpu");
}

// Pad reflect mode
// Disabled reason: GPU supplement - "MIRROR_REFLECT can only be used when rank(in[0]) is 4"
TEST_F(QnnGPUBackendTests, DISABLED_PadModeReflect) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "reflect")},
               ExpectedEPNodeAssignment::All,
               "gpu",
               has_constant_value);
}

// Pad edge mode
TEST_F(QnnGPUBackendTests, PadModeEdge) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "edge")},
               ExpectedEPNodeAssignment::All,
               "gpu",
               has_constant_value);
}

// Pad wrap mode not supported
TEST_F(QnnGPUBackendTests, PadModeWrap) {
  bool has_constant_value = false;
  RunPadOpTest(TestInputDef<float>({3, 2}, false, {1.0f, 1.2f, 2.3f, 3.4f, 4.5f, 5.6f}),
               TestInputDef<int64_t>({4}, true, {0, 2, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "wrap")},
               ExpectedEPNodeAssignment::None,  // not supported
               "gpu",
               has_constant_value);
}

// Pad 4d
TEST_F(QnnGPUBackendTests, Pad4d) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2}, false,
                                   {1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f,
                                    1.0f, 1.0f}),
               TestInputDef<int64_t>({8}, true, {0, 0, 0, 1, 0, 0, 0, 1}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "gpu");
}

// Pad 5d supported
TEST_F(QnnGPUBackendTests, Pad5d) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2, 2}, false, GetFloatDataInRange(1.0f, 10.0f, 16)),
               TestInputDef<int64_t>({10}, true, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {5.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::All,
               "gpu");
}

// Pad 6d supported
TEST_F(QnnGPUBackendTests, Pad6d) {
  RunPadOpTest(TestInputDef<float>({1, 2, 2, 2, 2, 2}, false, GetFloatDataInRange(1.0f, 10.0f, 32)),
               TestInputDef<int64_t>({12}, true, {0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0}),
               TestInputDef<float>({1}, true, {0.0f}),
               {test::MakeAttribute("mode", "constant")},
               ExpectedEPNodeAssignment::None,
               "gpu");
}

#endif  // (defined(_M_ARM64) || defined(_M_ARM64EC)) GPU tests

namespace {

void RunPadRequantization(const std::string& mode,
                          const std::vector<int64_t>& pads,
                          float input_scale, uint8_t input_zero,
                          float output_scale, uint8_t output_zero, bool explicit_constant = true) {
  GetTestModelFn build = [=](ModelTestBuilder& b) {
    std::vector<uint8_t> data(144);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 37 + 11) % 256);
    MakeTestInput<uint8_t>(b, "x", TestInputDef<uint8_t>({1, 4, 6, 6}, false, data));
    b.AddDequantizeLinearNode<uint8_t>("x_dq", "x", input_scale, input_zero, "xf");
    b.Make1DInitializer<int64_t>("pads", pads);
    std::vector<std::string> inputs{"xf", "pads"};
    if (mode == "constant" && explicit_constant) {
      b.MakeScalarInitializer<float>("value", 0.7f);
      inputs.push_back("value");
    }
    b.AddNode("pad", "Pad", inputs, {"mid"}, "", {b.MakeStringAttribute("mode", mode)});
    b.AddQuantizeLinearNode<uint8_t>("y_q", "mid", output_scale, output_zero, "y");
    b.AddDequantizeLinearNode<uint8_t>("y_dq", "y", output_scale, output_zero, "yf");
    b.MakeOutput("yf");
  };
  const std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_data_movement_" + test_name);
  std::filesystem::remove_all(directory);
  std::filesystem::create_directory(directory);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(directory); });
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  const auto verifier = ElementwiseAbsoluteVerifier(output_scale * 1.01f);
  RunQnnModelTest(build, options, 21, EPVerificationParams{ExpectedEPNodeAssignment::All, verifier});
  if (::testing::Test::IsSkipped()) return;
  const size_t conversions = (input_scale != output_scale || input_zero != output_zero) ? 1 : 0;
  AssertOpInQnnGraph(directory, "Convert", conversions);
}

}  // namespace

TEST_F(QnnHTPBackendTests, PadEqualEncodingHasNoConvert) {
  RunPadRequantization("edge", {0, 0, 1, 1, 0, 0, 1, 1}, 0.02f, 128, 0.02f, 128);
}

TEST_F(QnnHTPBackendTests, PadRequantizationModes) {
  for (const std::string mode : {"edge", "reflect", "constant"}) {
    SCOPED_TRACE(mode);
    RunPadRequantization(mode, {0, 0, 1, 1, 0, 0, 1, 1}, 0.02f, 200, 0.05f, 30);
  }
}

TEST_F(QnnHTPBackendTests, PadRequantizationDefaultConstant) {
  RunPadRequantization("constant", {0, 0, 1, 1, 0, 0, 1, 1},
                       0.02f, 200, 0.05f, 30, false);
}

TEST_F(QnnHTPBackendTests, PadRequantizationScaleOrZeroPoint) {
  RunPadRequantization("edge", {0, 0, 1, 1, 0, 0, 1, 1},
                       0.02819487f, 255, 0.02819487f, 88);
  RunPadRequantization("edge", {0, 0, 1, 1, 0, 0, 1, 1}, 0.02f, 128, 0.04f, 128);
}

TEST_F(QnnHTPBackendTests, PadRequantizationNegativeAndMixedPads) {
  for (const auto& pads : {std::vector<int64_t>{0, 0, -1, -1, 0, 0, -1, -1},
                           std::vector<int64_t>{0, 0, -1, 2, 0, 0, 2, -1}}) {
    RunPadRequantization("edge", pads, 0.02f, 200, 0.05f, 30);
    RunPadRequantization("constant", pads, 0.02f, 200, 0.05f, 30);
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
