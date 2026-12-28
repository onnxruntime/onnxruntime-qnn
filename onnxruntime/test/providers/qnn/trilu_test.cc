// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
namespace {

constexpr int kTriluOpset = 14;

ProviderOptions TriluOptions() {
  ProviderOptions options{{"backend_type", "htp"},
                          {"offload_graph_io_quantization", "0"},
                          {"enable_htp_fp16_precision", "1"}};
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  return options;
}

template <typename T>
GetTestModelFn BuildTrilu(const std::vector<int64_t>& shape, const std::vector<T>& data,
                          std::optional<int64_t> diagonal, std::optional<bool> upper,
                          bool dynamic_diagonal = false, bool constant_x = false) {
  return [=](ModelTestBuilder& builder) {
    if (constant_x) {
      builder.MakeInitializer<T>("X", shape, data);
    } else {
      builder.MakeInput<T>("X", shape, data);
    }
    std::vector<std::string> inputs{"X"};
    if (diagonal.has_value()) {
      if (dynamic_diagonal) {
        builder.MakeInput<int64_t>("k", {}, {*diagonal});
      } else {
        builder.MakeScalarInitializer<int64_t>("k", *diagonal);
      }
      inputs.push_back("k");
    }
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
    if (upper.has_value()) {
      attrs.push_back(MakeAttribute("upper", int64_t{*upper ? 1 : 0}));
    }
    const std::string trilu_output = constant_x ? "trilu_out" : "Y";
    builder.AddNode("Trilu_node", "Trilu", inputs, {trilu_output}, kOnnxDomain, attrs);
    if (constant_x) {
      // HTP requires a live graph input; keep the constant Trilu component before Add.
      builder.MakeInput<T>("bias", shape, std::vector<T>(data.size(), static_cast<T>(0.125f)));
      builder.AddNode("Add_node", "Add", {trilu_output, "bias"}, {"Y"}, kOnnxDomain);
    }
    builder.MakeOutput<T>("Y", shape);
  };
}

template <typename T>
std::vector<T> TriluData(const std::vector<int64_t>& shape) {
  std::vector<T> data;
  data.reserve(SizeOfShape(shape));
  for (size_t i = 0; i < SizeOfShape(shape); ++i) {
    // Use distinct values in every batch to detect incorrect batch indexing.
    data.emplace_back(static_cast<float>(i) * 0.0625f + 1.0001f);
  }
  return data;
}

template <typename T>
std::vector<T> TriluReference(const std::vector<int64_t>& shape, const std::vector<T>& data,
                              int64_t diagonal, bool upper) {
  const int64_t rows = shape[shape.size() - 2];
  const int64_t columns = shape.back();
  const size_t matrix_size = static_cast<size_t>(rows * columns);
  std::vector<T> result(data.size(), T{0.0f});
  for (size_t i = 0; i < data.size(); ++i) {
    const size_t offset = i % matrix_size;
    const int64_t row = static_cast<int64_t>(offset / static_cast<size_t>(columns));
    const int64_t column = static_cast<int64_t>(offset % static_cast<size_t>(columns));
    // Compare a bounded column-row difference to k directly. Adding or negating
    // k would overflow for INT64_MIN/MAX, which are valid scalar diagonals.
    const int64_t distance = column - row;
    if (upper ? distance >= diagonal : distance <= diagonal) {
      result[i] = data[i];
    }
  }
  return result;
}

template <typename T>
float TriluAsFloat(T value) {
  if constexpr (std::is_same_v<T, Ort::Float16_t>) {
    return value.ToFloat();
  } else {
    return value;
  }
}

template <typename T>
uint32_t TriluBits(T value) {
  static_assert(sizeof(T) <= sizeof(uint32_t));
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(T));
  return bits;
}

template <typename T>
void CheckTriluOutput(const std::vector<Ort::Value>& outputs, const std::vector<int64_t>& shape,
                      const std::vector<T>& expected) {
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetShape(), shape);
  ASSERT_EQ(info.GetElementCount(), expected.size());
  ASSERT_EQ(info.GetElementType(), (std::is_same_v<T, Ort::Float16_t>
                                        ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                        : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
  const T* actual = outputs[0].GetTensorData<T>();
  std::vector<float> finite_expected;
  std::vector<float> finite_actual;
  for (size_t i = 0; i < expected.size(); ++i) {
    SCOPED_TRACE(i);
    if (std::isnan(TriluAsFloat(expected[i]))) {
      EXPECT_TRUE(std::isnan(TriluAsFloat(actual[i])));
    } else if constexpr (std::is_same_v<T, Ort::Float16_t>) {
      // FP16 copies are exact, including retained negative zero, Inf signs,
      // and positive zero for discarded NaN/Inf/negative zero.
      EXPECT_EQ(TriluBits(actual[i]), TriluBits(expected[i]));
    } else {
      if (std::isinf(expected[i]) || expected[i] == 0.0f) {
        EXPECT_EQ(actual[i], expected[i]);
      } else {
        EXPECT_TRUE(std::isfinite(actual[i]));
        finite_expected.push_back(expected[i]);
        finite_actual.push_back(actual[i]);
      }
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (!finite_expected.empty()) {
      const std::vector<int64_t> finite_shape{static_cast<int64_t>(finite_expected.size())};
      auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      auto expected_value = Ort::Value::CreateTensor<float>(memory_info, finite_expected.data(), finite_expected.size(),
                                                            finite_shape.data(), finite_shape.size());
      auto actual_value = Ort::Value::CreateTensor<float>(memory_info, finite_actual.data(), finite_actual.size(),
                                                          finite_shape.data(), finite_shape.size());
      // Match TransposeFloat32OnHTP: HTP FP32 -> FP16 -> FP32 conversion uses
      // the established absolute verifier. Nonfinite values were checked above.
      ASSERT_NO_FATAL_FAILURE(VerifyOutput("Trilu finite values", expected_value, actual_value,
                                           ElementwiseAbsoluteVerifier(5e-3f)));
    }
  }
}

template <typename T>
void RunTrilu(const std::vector<int64_t>& shape, const std::vector<T>& data,
              std::optional<int64_t> diagonal, std::optional<bool> upper, bool constant_x = false) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildTrilu(shape, data, diagonal, upper, false, constant_x), kTriluOpset);
  const std::optional<GraphOptimizationLevel> graph_optimization =
      constant_x ? std::optional<GraphOptimizationLevel>{ORT_DISABLE_ALL} : std::nullopt;
  std::vector<Ort::Value> outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "Trilu", TriluOptions(),
                                         ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                         ORT_LOGGING_LEVEL_WARNING, {{kOrtSessionOptionsDisableCPUEPFallback, "1"}},
                                         graph_optimization));
  auto expected = TriluReference(shape, data, diagonal.value_or(0), upper.value_or(true));
  if (constant_x) {
    for (T& value : expected) {
      value = T{TriluAsFloat(value) + 0.125f};
    }
  }
  ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, shape, expected));
}

template <typename T>
void RunTriluRanks() {
  const std::vector<std::vector<int64_t>> shapes{{4, 6}, {2, 3, 4}, {2, 2, 2, 3}, {2, 1, 4, 1, 3}};
  for (const auto& shape : shapes) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    const auto data = TriluData<T>(shape);
    // Omit both k and upper to exercise ONNX defaults.
    ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, std::nullopt, std::nullopt));
    ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, std::nullopt, false));
  }
}

template <typename T>
void RunTriluDiagonals() {
  const std::vector<int64_t> shape{4, 6};
  const auto data = TriluData<T>(shape);
  const std::array<int64_t, 7> diagonals{0, 1, -1, 6, -4,
                                         std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
  for (bool upper : {false, true}) {
    SCOPED_TRACE(upper);
    for (int64_t diagonal : diagonals) {
      SCOPED_TRACE(diagonal);
      ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, diagonal, upper));
    }
  }
}

template <typename T>
void RunTriluNonunitRank5() {
  const std::vector<int64_t> shape{2, 2, 3, 4, 6};
  const auto data = TriluData<T>(shape);
  for (bool upper : {false, true}) {
    SCOPED_TRACE(upper);
    for (int64_t diagonal : {-1, 0, 1}) {
      SCOPED_TRACE(diagonal);
      ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, diagonal, upper));
    }
  }
}

template <typename T>
void RunTriluSpecialValues() {
  const std::vector<int64_t> shape{4, 6};
  const std::array<float, 5> values{std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(), -0.0f, 1.0001f};
  std::vector<T> data;
  for (size_t i = 0; i < SizeOfShape(shape); ++i) {
    data.emplace_back(values[i % values.size()]);
  }
  if constexpr (std::is_same_v<T, float>) {
    // HTP's reduced precision mode can change FP32 NaN and infinity before
    // Select. Put them below the diagonal so the test checks that they are
    // zeroed while finite values are retained. Native FP16 tests both paths.
    const std::vector<float> masked_data{
        1.0001f,
        -0.0f,
        2.0f,
        values[0],
        -0.0f,
        3.0f,
        values[1],
        values[2],
        4.0f,
    };
    ASSERT_NO_FATAL_FAILURE(RunTrilu({3, 3}, masked_data, 0, true));
    for (float& value : data) {
      if (!std::isfinite(value)) {
        value = 1.0f;
      }
    }
  }
  for (bool upper : {false, true}) {
    SCOPED_TRACE(upper);
    for (int64_t diagonal : {-1, 0, 1}) {
      SCOPED_TRACE(diagonal);
      ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, diagonal, upper));
    }
  }
}

template <typename T>
void RunTriluThinAndRectangularMatrices() {
  const std::vector<std::vector<int64_t>> shapes{{1, 1}, {1, 6}, {6, 1}, {2, 5}, {5, 2}};
  for (const auto& shape : shapes) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    const auto data = TriluData<T>(shape);
    // Include the last retained and first excluded diagonals on both sides.
    std::vector<int64_t> diagonals{0, shape[1] - 1, shape[1], 1 - shape[0], -shape[0]};
    std::sort(diagonals.begin(), diagonals.end());
    diagonals.erase(std::unique(diagonals.begin(), diagonals.end()), diagonals.end());
    for (bool upper : {false, true}) {
      SCOPED_TRACE(upper);
      for (int64_t diagonal : diagonals) {
        SCOPED_TRACE(diagonal);
        ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, diagonal, upper));
      }
    }
  }
}

template <typename T>
void RunTriluConstantInput() {
  const std::vector<int64_t> shape{2, 3};
  const auto data = TriluData<T>(shape);
  for (bool upper : {false, true}) {
    SCOPED_TRACE(upper);
    for (int64_t diagonal : {-1, 0, 1}) {
      SCOPED_TRACE(diagonal);
      // Disable ORT constant folding to exercise the QNN static x registration.
      ASSERT_NO_FATAL_FAILURE(RunTrilu(shape, data, diagonal, upper, true));
    }
  }
}

template <typename T>
void RunTriluEmptyOptionalDiagonal() {
  const std::vector<int64_t> shape{2, 3};
  const auto data = TriluData<T>(shape);
  for (bool upper : {false, true}) {
    SCOPED_TRACE(upper);
    const GetTestModelFn build = BuildTrilu(shape, data, std::nullopt, upper);
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, [build](ModelTestBuilder& builder) {
      build(builder);
      // ONNX also encodes an absent optional k as an empty second input name.
      builder.graph_->mutable_node(0)->add_input(""); }, kTriluOpset);
    std::vector<Ort::Value> outputs;
    ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "TriluEmptyOptionalDiagonal", TriluOptions(),
                                           ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                           ORT_LOGGING_LEVEL_WARNING, {{kOrtSessionOptionsDisableCPUEPFallback, "1"}}));
    ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, shape, TriluReference(shape, data, 0, upper)));
  }
}

template <typename T>
void RunTriluNamedTensorCollisions() {
  struct NamedCase {
    std::vector<int64_t> shape;
    const char* input_name;
    const char* output_name;
  };
  const std::vector<NamedCase> cases{
      {{2, 3}, "trilu_trilu_zero", "trilu_trilu_mask"},
      {{2, 3}, "trilu_trilu_mask", "trilu_trilu_zero"},
      {{2, 1, 2, 2, 3}, "trilu_trilu_reshape_input", "trilu_trilu_select_output"},
      {{2, 1, 2, 2, 3}, "trilu_trilu_select_output", "trilu_trilu_reshape_input"}};
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.input_name);
    SCOPED_TRACE(test_case.output_name);
    const auto data = TriluData<T>(test_case.shape);
    for (bool upper : {false, true}) {
      SCOPED_TRACE(upper);
      const GetTestModelFn build = [test_case, data, upper](ModelTestBuilder& builder) {
        builder.MakeInput<T>(test_case.input_name, test_case.shape, data);
        builder.MakeScalarInitializer<int64_t>("k", 0);
        builder.AddNode("trilu", "Trilu", {test_case.input_name, "k"}, {test_case.output_name}, kOnnxDomain,
                        {MakeAttribute("upper", int64_t{upper ? 1 : 0})});
        builder.MakeOutput<T>(test_case.output_name, test_case.shape);
      };
      std::unique_ptr<ModelAndBuilder> model;
      CreateModelInMemory(model, build, kTriluOpset);
      std::vector<Ort::Value> outputs;
      ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "TriluNamedTensorCollisions", TriluOptions(),
                                             ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                             ORT_LOGGING_LEVEL_WARNING, {{kOrtSessionOptionsDisableCPUEPFallback, "1"}}));
      ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, test_case.shape,
                                               TriluReference(test_case.shape, data, 0, upper)));
    }
  }

  // A tensor belonging to a later node must also be reserved before that node
  // is processed. Repeated upper Trilu with k=0 is idempotent.
  const std::vector<int64_t> shape{2, 3};
  const auto data = TriluData<T>(shape);
  const GetTestModelFn build = [shape, data](ModelTestBuilder& builder) {
    builder.MakeInput<T>("X", shape, data);
    builder.MakeScalarInitializer<int64_t>("k", 0);
    builder.AddNode("trilu", "Trilu", {"X", "k"}, {"first_result"}, kOnnxDomain);
    builder.AddNode("future", "Trilu", {"first_result", "k"}, {"trilu_trilu_zero"}, kOnnxDomain);
    builder.AddNode("final", "Trilu", {"trilu_trilu_zero", "k"}, {"Y"}, kOnnxDomain);
    builder.MakeOutput<T>("Y", shape);
  };
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build, kTriluOpset);
  std::vector<Ort::Value> outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "TriluFutureTensorCollision", TriluOptions(),
                                         ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                         ORT_LOGGING_LEVEL_WARNING, {{kOrtSessionOptionsDisableCPUEPFallback, "1"}},
                                         ORT_DISABLE_ALL));
  ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, shape, TriluReference(shape, data, 0, true)));
}

void CheckUnsupportedTrilu(const GetTestModelFn& build) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, build, kTriluOpset);
  // Keep Q/DQ nodes visible: graph transforms must not turn this support check
  // into a different model or hide the unsupported Trilu node.
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, options, kQnnExecutionProvider, TriluOptions());
  ScopedOrtSession scoped(std::move(ep),
                          Ort::Session(*GetOrtEnv(), model->model_data.data(), model->model_data.size(), options));
  size_t trilu_nodes = 0;
  for (const auto& subgraph : scoped.session().GetEpGraphAssignmentInfo()) {
    for (const auto& node : subgraph.GetNodes()) {
      if (node.GetName() == "Trilu_node") {
        ++trilu_nodes;
        EXPECT_EQ(subgraph.GetEpName(), kCpuExecutionProvider);
      }
    }
  }
  ASSERT_EQ(trilu_nodes, 1u);
}

template <typename T>
void RunTriluContextRoundTrip() {
  const std::vector<int64_t> shape{2, 3, 4};
  const auto data = TriluData<T>(shape);
  const auto expected = TriluReference(shape, data, -1, false);
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, BuildTrilu(shape, data, -1, false), kTriluOpset);

  // All generated files are in the existing external temporary-directory helper.
  QnnScopedTempDir temp;
  const auto model_path = temp.path() / "trilu.onnx";
  const auto context_path = temp.path() / "trilu_ctx.onnx";
  {
    std::ofstream stream(model_path, std::ios::binary);
    ASSERT_TRUE(stream.good());
    stream.write(model->model_data.data(), static_cast<std::streamsize>(model->model_data.size()));
    ASSERT_TRUE(stream.good());
  }
  std::string exported_model;
  {
    std::ifstream stream(model_path, std::ios::binary);
    ASSERT_TRUE(stream.good());
    ONNX_NAMESPACE::ModelProto proto;
    ASSERT_TRUE(proto.ParseFromIstream(&stream));
    ASSERT_TRUE(proto.SerializeToString(&exported_model));
  }

  const auto provider_options = TriluOptions();
  std::vector<Ort::Value> outputs;
  const std::string context_file = context_path.string();
  ASSERT_NO_FATAL_FAILURE(InferenceModel(exported_model, "TriluExport", provider_options,
                                         ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                         ORT_LOGGING_LEVEL_ERROR,
                                         {{kOrtSessionOptionsDisableCPUEPFallback, "1"},
                                          {kOrtSessionOptionEpContextEnable, "1"},
                                          {kOrtSessionOptionEpContextEmbedMode, "1"},
                                          {kOrtSessionOptionEpContextFilePath, context_file}}));
  ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, shape, expected));
  ASSERT_TRUE(std::filesystem::exists(context_path));

  std::string context_model;
  {
    std::ifstream stream(context_path, std::ios::binary);
    ASSERT_TRUE(stream.good());
    ONNX_NAMESPACE::ModelProto proto;
    ASSERT_TRUE(proto.ParseFromIstream(&stream));
    ASSERT_EQ(proto.graph().node_size(), 1);
    ASSERT_EQ(proto.graph().node(0).op_type(), "EPContext");
    ASSERT_TRUE(proto.SerializeToString(&context_model));
  }
  outputs.clear();
  ASSERT_NO_FATAL_FAILURE(InferenceModel(context_model, "TriluContext", provider_options,
                                         ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                         ORT_LOGGING_LEVEL_ERROR,
                                         {{kOrtSessionOptionsDisableCPUEPFallback, "1"},
                                          {kOrtSessionOptionEpContextFilePath, context_file}}));
  ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, shape, expected));
}

}  // namespace

TEST_F(QnnHTPBackendTests, Trilu_Float32_DefaultDiagonal_Ranks2To5) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluRanks<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_DefaultDiagonal_Ranks2To5) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluRanks<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_ConstantDiagonals) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluDiagonals<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_ConstantDiagonals) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluDiagonals<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_NonunitRank5LeadingAxes) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluNonunitRank5<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_NonunitRank5LeadingAxes) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluNonunitRank5<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_MaskedNonfiniteAndZero) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluSpecialValues<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_NaNInfSignedZero) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluSpecialValues<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_ThinAndRectangularMatrices) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluThinAndRectangularMatrices<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_ThinAndRectangularMatrices) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluThinAndRectangularMatrices<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_ConstantInput) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluConstantInput<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_ConstantInput) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluConstantInput<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_EmptyOptionalDiagonal) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluEmptyOptionalDiagonal<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_EmptyOptionalDiagonal) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluEmptyOptionalDiagonal<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_NamedTensorCollisions) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluNamedTensorCollisions<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_NamedTensorCollisions) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluNamedTensorCollisions<Ort::Float16_t>();
}

TEST_F(QnnHTPBackendTests, Trilu_DynamicDiagonal_NotAssigned) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::vector<int64_t> shape{4, 6};
  CheckUnsupportedTrilu(BuildTrilu(shape, TriluData<Ort::Float16_t>(shape), 1, true, true));
}

TEST_F(QnnHTPBackendTests, Trilu_UnsupportedTypes_NotAssigned) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::vector<int64_t> shape{4, 6};
  ASSERT_NO_FATAL_FAILURE(CheckUnsupportedTrilu(BuildTrilu<int32_t>(shape, std::vector<int32_t>(24, 3), 0, true)));
  ASSERT_NO_FATAL_FAILURE(CheckUnsupportedTrilu(BuildTrilu<double>(shape, std::vector<double>(24, 1.5), 0, false)));
}

TEST_F(QnnHTPBackendTests, Trilu_Rank6_NotAssigned) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::vector<int64_t> shape{1, 2, 1, 2, 3, 4};
  CheckUnsupportedTrilu(BuildTrilu(shape, TriluData<Ort::Float16_t>(shape), 0, true));
}

TEST_F(QnnHTPBackendTests, Trilu_FloatInQDQGraph) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::vector<int64_t> shape{4, 6};
  constexpr float kScale = 0.125f;
  std::vector<float> data;
  for (size_t i = 0; i < SizeOfShape(shape); ++i) {
    // Keep quantization away from ties to isolate the float Trilu between QDQ groups.
    data.push_back(static_cast<float>(i) * kScale + 1.02f);
  }
  std::unique_ptr<ModelAndBuilder> model;
  const GetTestModelFn build = [shape, data](ModelTestBuilder& builder) {
    builder.MakeInput<float>("X", shape, data);
    const auto input = AddQDQNodePair<uint8_t>(builder, "input_qdq", "X", 0.125f, uint8_t{0});
    builder.MakeScalarInitializer<int64_t>("k", 0);
    builder.AddNode("Trilu_node", "Trilu", {input, "k"}, {"trilu_out"}, kOnnxDomain);
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "output_qdq", "trilu_out", 0.125f, uint8_t{0});
  };
  CreateModelInMemory(model, build, kTriluOpset);
  std::vector<Ort::Value> outputs;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model->model_data, "TriluFloatInQDQ", TriluOptions(),
                                         ExpectedEPNodeAssignment::All, model->builder.feeds_, outputs,
                                         ORT_LOGGING_LEVEL_WARNING, {{kOrtSessionOptionsDisableCPUEPFallback, "1"}}));
  // All input values lie within the UINT8 range, so Q/DQ rounds to multiples
  // of the scale without saturation. Apply input and output Q/DQ explicitly.
  std::vector<float> quantized_input;
  for (float value : data) {
    quantized_input.push_back(RoundHalfToEven(value / kScale) * kScale);
  }
  auto expected = TriluReference(shape, quantized_input, 0, true);
  for (float& value : expected) {
    value = RoundHalfToEven(value / kScale) * kScale;
  }
  ASSERT_NO_FATAL_FAILURE(CheckTriluOutput(outputs, shape, expected));
}

TEST_F(QnnHTPBackendTests, Trilu_Float32_ExportAndContextRoundTrip) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluContextRoundTrip<float>();
}

TEST_F(QnnHTPBackendTests, Trilu_Float16_ExportAndContextRoundTrip) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunTriluContextRoundTrip<Ort::Float16_t>();
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
