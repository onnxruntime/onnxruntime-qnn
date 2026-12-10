// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
namespace {

struct DftTestOptions {
  int opset = 20;
  std::optional<int64_t> axis;
  std::optional<int64_t> length;
  bool constant_axis = true;
  bool constant_length = true;
  bool inverse = false;
  bool onesided = false;
};

static ProviderOptions DftHtpOptions() {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  return options;
}

// Mixed signs and asymmetric real/imaginary samples expose conjugation, scaling,
// batch permutation and complex recombination errors that a constant signal hides.
template <typename T = float>
static TestInputDef<T> DftSignal(const std::vector<int64_t>& shape) {
  const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{});
  std::vector<T> data(static_cast<size_t>(count));
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<T>((static_cast<int>((i * 7 + 3) % 23) - 11) * 0.125 +
                             static_cast<double>(i % 5) * 0.03125);
  }
  return TestInputDef<T>(shape, false, std::move(data));
}

static std::vector<ONNX_NAMESPACE::AttributeProto> DftAttributes(const DftTestOptions& options) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attributes{
      MakeAttribute("inverse", static_cast<int64_t>(options.inverse)),
      MakeAttribute("onesided", static_cast<int64_t>(options.onesided))};
  if (options.opset < 20 && options.axis.has_value()) {
    attributes.push_back(MakeAttribute("axis", *options.axis));
  }
  return attributes;
}

template <typename LengthType = int64_t>
static std::vector<std::string> MakeDftInputs(ModelTestBuilder& builder,
                                              const std::string& signal,
                                              const std::string& prefix,
                                              const DftTestOptions& options) {
  std::vector<std::string> inputs{signal};
  if (options.length.has_value()) {
    const std::string name = prefix + "_length";
    MakeTestInput<LengthType>(builder, name,
                              TestInputDef<LengthType>({}, options.constant_length,
                                                       {static_cast<LengthType>(*options.length)}));
    inputs.push_back(name);
  }
  if (options.opset >= 20 && options.axis.has_value()) {
    if (!options.length.has_value()) inputs.emplace_back();
    const std::string name = prefix + "_axis";
    MakeTestInput<int64_t>(builder, name, TestInputDef<int64_t>({}, options.constant_axis, {*options.axis}));
    inputs.push_back(name);
  }
  return inputs;
}

template <typename SignalType = float, typename LengthType = int64_t>
static void RunDftOpTest(const TestInputDef<SignalType>& signal,
                         const DftTestOptions& options = {},
                         ExpectedEPNodeAssignment assignment = ExpectedEPNodeAssignment::All,
                         float absolute_error = 3e-3f) {
  const auto build = [signal, options](ModelTestBuilder& builder) {
    MakeTestInput<SignalType>(builder, "signal", signal);
    auto shape = signal.GetShape();
    int64_t axis = options.axis.value_or(options.opset < 20 ? 1 : -2);
    if (axis < 0) axis += static_cast<int64_t>(shape.size());
    const bool irfft = options.inverse && options.onesided;
    const int64_t extent = shape[static_cast<size_t>(axis)];
    const int64_t length = options.length.value_or(irfft ? 2 * (extent - 1) : extent);
    shape[static_cast<size_t>(axis)] = options.onesided && !irfft ? length / 2 + 1 : length;
    shape.back() = irfft ? 1 : 2;
    // Explicit metadata lets valid dynamic controls reach EP capability checking.
    builder.MakeOutput<SignalType>("output", shape);
    builder.AddNode("dft", "DFT", MakeDftInputs<LengthType>(builder, "signal", "dft", options),
                    {"output"}, kOnnxDomain, DftAttributes(options));
  };
  RunQnnModelTest(build, DftHtpOptions(), options.opset,
                  EPVerificationParams{assignment, ElementwiseAbsoluteVerifier(absolute_error)});
}

// Run only the QNN-enabled session. This avoids the shared comparator's lack of
// FP64 support and the CPU IRFFT kernel's dependence on the original half-spectrum
// extent when an explicit transform length crops or pads that spectrum.
template <typename SignalType>
static void RunDftReferenceTest(const TestInputDef<SignalType>& signal,
                                const DftTestOptions& options,
                                const std::vector<int64_t>& output_shape,
                                const std::vector<double>& expected,
                                ExpectedEPNodeAssignment assignment = ExpectedEPNodeAssignment::All,
                                double absolute_error = 3e-3) {
  const auto provider_options = DftHtpOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  const auto build = [signal, options, output_shape](ModelTestBuilder& builder) {
    MakeTestInput<SignalType>(builder, "signal", signal);
    builder.MakeOutput<SignalType>("output", output_shape);
    builder.AddNode("dft", "DFT", MakeDftInputs(builder, "signal", "dft", options),
                    {"output"}, kOnnxDomain, DftAttributes(options));
  };
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build, options.opset);
  RegisteredEpDeviceUniquePtr device;
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  session_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  RegisterQnnEpLibrary(device, session_options, kQnnExecutionProvider, provider_options);
  ScopedOrtSession session(std::move(device),
                           Ort::Session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), session_options));
  ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(session.session(), kQnnExecutionProvider, assignment));
  std::vector<Ort::Value> outputs;
  RunWithEP(session.session(), Ort::RunOptions{nullptr}, model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), output_shape);
  ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetElementCount(), expected.size());
  const auto* actual = outputs[0].GetTensorData<SignalType>();
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(static_cast<double>(actual[i]), expected[i], absolute_error) << "Output element " << i;
  }
}

// Evaluate the real inverse Fourier series directly. Positive-frequency pairs
// contribute twice their real part; DC and even-length Nyquist contribute once.
// Reading only bins below K independently expresses half-spectrum crop/pad.
static std::vector<double> IrfftReference(const TestInputDef<float>& signal, size_t axis, int64_t length) {
  const auto& shape = signal.GetShape();
  const auto& data = signal.GetRawData();
  const int64_t bins = shape[axis];
  const int64_t required_bins = length / 2 + 1;
  const auto outer = std::accumulate(shape.begin(), shape.begin() + axis, int64_t{1}, std::multiplies<int64_t>{});
  const auto inner = std::accumulate(shape.begin() + axis + 1, shape.end() - 1,
                                     int64_t{1}, std::multiplies<int64_t>{});
  std::vector<double> expected(static_cast<size_t>(outer * length * inner));
  const double two_pi = 2 * std::acos(-1.0);
  for (int64_t batch = 0; batch < outer; ++batch) {
    for (int64_t channel = 0; channel < inner; ++channel) {
      for (int64_t sample = 0; sample < length; ++sample) {
        double sum = 0;
        for (int64_t bin = 0; bin < std::min(bins, required_bins); ++bin) {
          const size_t index = static_cast<size_t>(((batch * bins + bin) * inner + channel) * 2);
          const bool edge = bin == 0 || (length % 2 == 0 && bin == length / 2);
          const double phase = two_pi * static_cast<double>(bin * sample) / static_cast<double>(length);
          const double real = static_cast<double>(data[index]);
          const double imaginary = edge ? 0.0 : static_cast<double>(data[index + 1]);
          sum += (edge ? 1.0 : 2.0) * (real * std::cos(phase) - imaginary * std::sin(phase));
        }
        expected[static_cast<size_t>((batch * length + sample) * inner + channel)] = sum / length;
      }
    }
  }
  return expected;
}

static void RunIrfftOpTest(const TestInputDef<float>& signal, DftTestOptions options = {}) {
  options.inverse = true;
  options.onesided = true;
  auto output_shape = signal.GetShape();
  int64_t axis = options.axis.value_or(options.opset < 20 ? 1 : -2);
  if (axis < 0) axis += static_cast<int64_t>(output_shape.size());
  const auto normalized_axis = static_cast<size_t>(axis);
  const int64_t length = options.length.value_or(2 * (output_shape[normalized_axis] - 1));
  output_shape[normalized_axis] = length;
  output_shape.back() = 1;
  RunDftReferenceTest(signal, options, output_shape, IrfftReference(signal, normalized_axis, length));
}

// Quantization conversions may partition separately. Inspect DFT's own provider
// and compare the complete graph to CPU without assuming where those conversions run.
static void RunDftQuantizationRejectionTest(const GetTestModelFn& build) {
  const auto provider_options = DftHtpOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build, 20);
  std::vector<Ort::Value> expected;
  InferenceModelCPU(model->model_data, "DFT_QDQ_CPU", model->builder.feeds_, expected);
  RegisteredEpDeviceUniquePtr device;
  Ort::SessionOptions options;
  options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);
  RegisterQnnEpLibrary(device, options, kQnnExecutionProvider, provider_options);
  ScopedOrtSession session(std::move(device),
                           Ort::Session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), options));
  bool found_dft = false;
  for (const auto& subgraph : session.session().GetEpGraphAssignmentInfo()) {
    for (const auto& node : subgraph.GetNodes()) {
      if (node.GetName() == "dft") {
        found_dft = true;
        EXPECT_EQ(subgraph.GetEpName(), kCpuExecutionProvider);
      }
    }
  }
  ASSERT_TRUE(found_dft) << "DFT was missing from recorded node assignments";
  std::vector<Ort::Value> outputs;
  RunWithEP(session.session(), Ort::RunOptions{nullptr}, model->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), expected.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    VerifyOutput(session.session().GetOutputNames()[i], expected[i], outputs[i], ElementwiseAbsoluteVerifier(3e-3f));
  }
}

}  // namespace

TEST_F(QnnHTPBackendTests, DftOp_RealForwardFullSpectrum) {
  RunDftOpTest(DftSignal({2, 8, 1}));
}

TEST_F(QnnHTPBackendTests, DftOp_RealForwardOnesided) {
  DftTestOptions options;
  options.onesided = true;
  RunDftOpTest(DftSignal({2, 16, 1}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_RealInverse) {
  DftTestOptions options;
  options.inverse = true;
  RunDftOpTest(DftSignal({2, 8, 1}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_ComplexForward) {
  RunDftOpTest(DftSignal({2, 8, 2}));
}

TEST_F(QnnHTPBackendTests, DftOp_ComplexInverse) {
  DftTestOptions options;
  options.inverse = true;
  RunDftOpTest(DftSignal({2, 16, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_Opset17DefaultAxis) {
  DftTestOptions options;
  options.opset = 17;
  RunDftOpTest(DftSignal({2, 8, 3, 1}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_Opset20DefaultAxis) {
  RunDftOpTest(DftSignal({2, 3, 8, 2}));
}

TEST_F(QnnHTPBackendTests, DftOp_Opset17NegativeAxis) {
  DftTestOptions options;
  options.opset = 17;
  options.axis = -3;
  RunDftOpTest(DftSignal({2, 8, 3, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_Opset20AxisWithOmittedLength) {
  DftTestOptions options;
  options.axis = 1;  // The ONNX inputs are [signal, "", axis].
  RunDftOpTest(DftSignal({2, 8, 3, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_Opset20NegativeAxis) {
  DftTestOptions options;
  options.axis = -3;
  options.inverse = true;
  RunDftOpTest(DftSignal({2, 8, 3, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_AxisZero) {
  for (const int opset : {17, 20}) {
    SCOPED_TRACE(opset);
    DftTestOptions options;
    options.opset = opset;
    options.axis = 0;
    RunDftOpTest(DftSignal({8, 2, 3, 1}), options);
  }
}

TEST_F(QnnHTPBackendTests, DftOp_RankTwoRealAndComplex) {
  for (const int64_t components : {1, 2}) {
    SCOPED_TRACE(components);
    DftTestOptions options;
    options.opset = 17;
    options.axis = 0;
    RunDftOpTest(DftSignal({8, components}), options);
  }
}

TEST_F(QnnHTPBackendTests, DftOp_MultipleBatchDimensions) {
  RunDftOpTest(DftSignal({2, 3, 8, 1}));
  DftTestOptions options;
  options.inverse = true;
  RunDftOpTest(DftSignal({2, 3, 8, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_Int32AndInt64EqualLength) {
  DftTestOptions options;
  options.length = 8;
  RunDftOpTest<float, int32_t>(DftSignal({2, 8, 1}), options);
  RunDftOpTest<float, int64_t>(DftSignal({2, 8, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_CropRealAndComplex) {
  DftTestOptions options;
  options.length = 8;
  options.onesided = true;
  RunDftOpTest<float, int32_t>(DftSignal({2, 12, 1}), options);
  options.onesided = false;
  options.inverse = true;
  RunDftOpTest(DftSignal({2, 12, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_PadRealAndComplex) {
  DftTestOptions options;
  options.length = 16;
  options.inverse = true;
  RunDftOpTest<float, int32_t>(DftSignal({2, 11, 1}), options);
  options.inverse = false;
  // At magnitude 9, FP16 rounding permits half an ULP (0.00390625).
  // Native HTP returned 9.20312595 for CPU's 9.19974709; allow 0.005 here.
  RunDftOpTest(DftSignal({2, 11, 2}), options, ExpectedEPNodeAssignment::All, 5e-3f);
}

TEST_F(QnnHTPBackendTests, DftOp_LengthOneDirectPath) {
  for (const int64_t components : {1, 2}) {
    for (const bool inverse : {false, true}) {
      SCOPED_TRACE(components);
      SCOPED_TRACE(inverse);
      DftTestOptions options;
      options.inverse = inverse;
      RunDftOpTest(DftSignal({2, 3, 1, components}), options);
      options.length = 1;
      RunDftOpTest(DftSignal({2, 3, 4, components}), options);
    }
  }
  DftTestOptions options;
  options.length = 1;
  options.onesided = true;
  RunDftOpTest(DftSignal({2, 4, 1}), options);
}

// These are exact-length capability probes. An SDK limitation must lead to
// fallback; changing to a larger FFT would change the ONNX result.
TEST_F(QnnHTPBackendTests, DftOp_NonPowerOfTwoLengths) {
  for (const int64_t length : {3, 5, 6, 10, 17}) {
    SCOPED_TRACE(length);
    RunDftOpTest(DftSignal({2, length, 1}));
  }
}

TEST_F(QnnHTPBackendTests, DftOp_SharedInputMultipleTransforms) {
  const auto build = [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 2}));
    builder.MakeOutput("forward_output");
    builder.MakeOutput("inverse_output");
    builder.AddNode("forward_dft", "DFT", {"signal"}, {"forward_output"});
    builder.AddNode("inverse_dft", "DFT", {"signal"}, {"inverse_output"}, kOnnxDomain,
                    {MakeAttribute("inverse", int64_t{1})});
  };
  RunQnnModelTest(build, DftHtpOptions(), 20,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(3e-3f)});
}

TEST_F(QnnHTPBackendTests, DftOp_ComplexForwardInverseRoundTrip) {
  const auto build = [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 2}));
    builder.MakeOutput("spectrum");
    builder.MakeOutput("round_trip");
    builder.AddNode("forward_dft", "DFT", {"signal"}, {"spectrum"});
    builder.AddNode("inverse_dft", "DFT", {"spectrum"}, {"round_trip"}, kOnnxDomain,
                    {MakeAttribute("inverse", int64_t{1})});
  };
  RunQnnModelTest(build, DftHtpOptions(), 20,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(3e-3f)});
}

TEST_F(QnnHTPBackendTests, DftOp_DynamicAxisFallsBack) {
  DftTestOptions options;
  options.axis = 1;
  options.constant_axis = false;
  RunDftOpTest(DftSignal({2, 8, 3, 2}), options, ExpectedEPNodeAssignment::None);
}

TEST_F(QnnHTPBackendTests, DftOp_DynamicInt32AndInt64LengthFallsBack) {
  DftTestOptions options;
  options.length = 8;
  options.constant_length = false;
  RunDftOpTest<float, int32_t>(DftSignal({2, 12, 1}), options, ExpectedEPNodeAssignment::None);
  RunDftOpTest<float, int64_t>(DftSignal({2, 12, 2}), options, ExpectedEPNodeAssignment::None);
}

TEST_F(QnnHTPBackendTests, DftOp_Float64FallsBack) {
  const auto signal = DftSignal<double>({2, 8, 2});
  const auto& data = signal.GetRawData();
  std::vector<double> expected(data.size());
  const double two_pi = 2 * std::acos(-1.0);
  for (size_t batch = 0; batch < 2; ++batch) {
    for (size_t bin = 0; bin < 8; ++bin) {
      for (size_t sample = 0; sample < 8; ++sample) {
        const double phase = -two_pi * static_cast<double>(bin * sample) / 8;
        const size_t input_index = (batch * 8 + sample) * 2;
        const size_t output_index = (batch * 8 + bin) * 2;
        expected[output_index] += data[input_index] * std::cos(phase) - data[input_index + 1] * std::sin(phase);
        expected[output_index + 1] += data[input_index] * std::sin(phase) + data[input_index + 1] * std::cos(phase);
      }
    }
  }
  RunDftReferenceTest(signal, {}, {2, 8, 2}, expected, ExpectedEPNodeAssignment::None, 1e-8);
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftDefaultEvenLength) {
  RunIrfftOpTest(DftSignal({2, 5, 2}));
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftExplicitOddLength) {
  DftTestOptions options;
  options.length = 9;
  RunIrfftOpTest(DftSignal({2, 5, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftRankTwoAxisZero) {
  for (const int opset : {17, 20}) {
    SCOPED_TRACE(opset);
    DftTestOptions options;
    options.opset = opset;
    options.axis = 0;
    RunIrfftOpTest(DftSignal({5, 2}), options);
  }
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftNonInnermostBatchedAxis) {
  DftTestOptions options;
  options.axis = -3;
  RunIrfftOpTest(DftSignal({2, 5, 3, 2}), options);
  options.axis = 0;
  RunIrfftOpTest(DftSignal({5, 2, 3, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftHalfSpectrumCropAndPad) {
  DftTestOptions options;
  options.length = 8;
  RunIrfftOpTest(DftSignal({2, 6, 2}), options);
  RunIrfftOpTest(DftSignal({2, 3, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftLengthOneAndTwo) {
  DftTestOptions options;
  options.length = 1;
  RunIrfftOpTest(TestInputDef<float>({2, 1, 2}, false, {2.5f, 7.0f, -1.25f, -9.0f}), options);
  options.length = 2;
  RunIrfftOpTest(DftSignal({2, 2, 2}), options);
}

TEST_F(QnnHTPBackendTests, DftOp_IrfftDiscardsDcAndNyquistImaginaryComponents) {
  RunIrfftOpTest(TestInputDef<float>({1, 5, 2}, false,
                                     {2.0f, 7.0f, 1.0f, -3.0f, -4.0f, 2.0f, 3.0f, 1.0f, -5.0f, 11.0f}));
  RunIrfftOpTest(TestInputDef<float>({1, 5, 2}, false,
                                     {2.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, -3.0f,
                                      -4.0f, 2.0f, 3.0f, 1.0f, -5.0f, std::numeric_limits<float>::infinity()}));
}

TEST_F(QnnHTPBackendTests, DftOp_RfftIrfftRoundTrip) {
  const auto build = [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 1}));
    builder.MakeOutput("spectrum");
    builder.MakeOutput("round_trip");
    builder.AddNode("rfft", "DFT", {"signal"}, {"spectrum"}, kOnnxDomain,
                    {MakeAttribute("onesided", int64_t{1})});
    builder.AddNode("irfft", "DFT", {"spectrum"}, {"round_trip"}, kOnnxDomain,
                    {MakeAttribute("inverse", int64_t{1}), MakeAttribute("onesided", int64_t{1})});
  };
  RunQnnModelTest(build, DftHtpOptions(), 20,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(3e-3f)});
}

TEST_F(QnnHTPBackendTests, DftOp_QDQFallsBack) {
  const auto build = [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 1}));
    const std::string dequantized = AddQDQNodePair<uint8_t>(builder, "input", "signal", 0.025f, 128);
    builder.AddNode("dft", "DFT", {dequantized}, {"spectrum"});
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "output", "spectrum", 0.125f, 128);
  };
  RunQnnModelTest(build, DftHtpOptions(), 20,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier(1e-5f)});
}

TEST_F(QnnHTPBackendTests, DftOp_InputOnlyDequantizationFallsBack) {
  RunDftQuantizationRejectionTest([](ModelTestBuilder& builder) {
    builder.MakeInput<uint8_t>("signal", {2, 8, 1},
                               {88, 139, 152, 119, 109, 169, 132, 101, 155, 123, 117, 145, 95, 160, 126, 140});
    builder.AddDequantizeLinearNode<uint8_t>("input_dq", "signal", 0.025f, 128, "dequantized");
    builder.AddNode("dft", "DFT", {"dequantized"}, {"output"});
    builder.MakeOutput("output");
  });
}

TEST_F(QnnHTPBackendTests, DftOp_OutputOnlyQuantizationFallsBack) {
  RunDftQuantizationRejectionTest([](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 1}));
    builder.AddNode("dft", "DFT", {"signal"}, {"spectrum"});
    builder.AddQuantizeLinearNode<uint8_t>("output_q", "spectrum", 0.125f, 128, "output");
    builder.MakeOutput("output");
  });
}

TEST_F(QnnHTPBackendTests, DftOp_MismatchedQuantizationEncodingFallsBack) {
  RunDftQuantizationRejectionTest([](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 1}));
    const auto input = AddQDQNodePair<uint8_t>(builder, "input", "signal", 0.025f, 128);
    builder.AddNode("dft", "DFT", {input}, {"spectrum"});
    AddQDQNodePairWithOutputAsGraphOutput<int8_t>(builder, "output", "spectrum", 0.125f, 0);
  });
}

TEST_F(QnnHTPBackendTests, DftOp_MixedQuantizedAndFloatConsumersFallBack) {
  RunDftQuantizationRejectionTest([](ModelTestBuilder& builder) {
    // Impulses yield exact spectra at multiples of the output scale, so this
    // branching/fallback check does not depend on QuantizeLinear tie rounding.
    MakeTestInput<float>(builder, "signal", TestInputDef<float>({2, 8, 1}, false, {1.0f, 0, 0, 0, 0, 0, 0, 0, -1.25f, 0, 0, 0, 0, 0, 0, 0}));
    builder.AddNode("dft", "DFT", {"signal"}, {"spectrum"});
    builder.MakeOutput("spectrum");
    builder.AddNode("float_consumer", "Neg", {"spectrum"}, {"float_output"});
    builder.MakeOutput("float_output");
    builder.AddQuantizeLinearNode<uint8_t>("output_q", "spectrum", 0.125f, 128, "quantized_output");
    builder.MakeOutput("quantized_output");
  });
}

TEST_F(QnnHTPBackendTests, DftOp_ContextGenerationAndReload) {
  const auto provider_options = DftHtpOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(provider_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  QnnScopedTempDir temporary;
  const auto context_file = temporary.path() / "dft_ctx.onnx";
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 2}));
    builder.AddNode("dft", "DFT", {"signal"}, {"output"}, kOnnxDomain,
                    {MakeAttribute("inverse", int64_t{1})});
    builder.MakeOutput("output"); }, 20);
  std::vector<Ort::Value> expected;
  InferenceModelCPU(model->model_data, "DFT_Context_CPU", model->builder.feeds_, expected);
  {
    RegisteredEpDeviceUniquePtr device;
    Ort::SessionOptions options;
    options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
    options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    options.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, context_file.string().c_str());
    RegisterQnnEpLibrary(device, options, kQnnExecutionProvider, provider_options);
    ScopedOrtSession session(std::move(device),
                             Ort::Session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), options));
    ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(session.session(), kQnnExecutionProvider,
                                                   ExpectedEPNodeAssignment::All));
    std::vector<Ort::Value> outputs;
    RunWithEP(session.session(), Ort::RunOptions{nullptr}, model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    VerifyOutput("output", expected[0], outputs[0], ElementwiseAbsoluteVerifier(3e-3f));
    ASSERT_TRUE(std::filesystem::exists(context_file));
  }
  {
    RegisteredEpDeviceUniquePtr device;
    Ort::SessionOptions options;
    options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
    RegisterQnnEpLibrary(device, options, kQnnExecutionProvider, provider_options);
    ScopedOrtSession session(std::move(device), Ort::Session(*GetOrtEnv(), context_file.c_str(), options));
    ASSERT_NO_FATAL_FAILURE(VerifyEPNodeAssignment(session.session(), kQnnExecutionProvider,
                                                   ExpectedEPNodeAssignment::All));
    std::vector<Ort::Value> outputs;
    RunWithEP(session.session(), Ort::RunOptions{nullptr}, model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    VerifyOutput("output", expected[0], outputs[0], ElementwiseAbsoluteVerifier(3e-3f));
  }
}

TEST_F(QnnHTPBackendTests, DftOp_StftRectangularWindowDefault) {
  const auto build = [](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "signal", DftSignal({2, 8, 1}));
    builder.MakeInitializer<int64_t>("frame_step", {}, {8});
    builder.MakeInitializer<int64_t>("frame_length", {}, {8});
    builder.MakeOutput("output");
    // Preserve the omitted window's slot, as required by the ONNX schema.
    builder.AddNode("stft", "STFT", {"signal", "frame_step", "", "frame_length"}, {"output"},
                    kOnnxDomain, {MakeAttribute("onesided", int64_t{0})});
  };
  RunQnnModelTest(build, DftHtpOptions(), 17,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(3e-3f)});
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
