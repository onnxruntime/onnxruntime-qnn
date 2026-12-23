// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/depthtospace_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/abs_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/ceil_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/exp_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/floor_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/log_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/neg_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/round_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sign_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sqrt_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/unary_qdq_utils.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename QType>
GetTestModelFn BuildQDQSessionModel(const GetTestModelFn& f32,
                                    const GetTestQDQModelFn<QType>& qdq, int opset) {
  return [f32, qdq, opset](ModelTestBuilder& builder) {
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, f32, opset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model->model_data, "unary_snapshot_f32", model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::vector<QuantParams<QType>> params{GetDataQuantParams<QType>(
        gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
    qdq(builder, params);
  };
}

template <typename QType>
inline GetTestModelFn BuildSumQDQSessionModel(const SimpleSumSpec& spec) {
  auto f32 = BuildSumFp32Model(spec);
  auto qdq = BuildSumQDQModel<QType>(spec);
  return [f32, qdq, opset = spec.opset](ModelTestBuilder& builder) {
    std::unique_ptr<ModelAndBuilder> model;
    CreateModelInMemory(model, f32, opset);
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model->model_data, "sum_snapshot_f32", model->builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    std::vector<QuantParams<QType>> params{GetDataQuantParams<QType>(
        gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()))};
    qdq(builder, params);
  };
}

void AssertSumGraph(const nlohmann::json& graph, const SimpleSumSpec& spec) {
  const auto& tensors = graph.at("graph").at("tensors");
  std::vector<const nlohmann::json*> adds;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type") == "ElementWiseAdd") adds.push_back(&node);
  }
  ASSERT_EQ(adds.size(), spec.input_count - 1);
  const std::vector<int64_t> shape = spec.broadcast ? std::vector<int64_t>{2, 3, 4}
                                                    : std::vector<int64_t>{1, 2, 2, 2};
  // Check actual producer/consumer connectivity; JSON comparison alone is not
  // the oracle for the variadic fold contract.
  std::string previous;
  for (const auto* node : adds) {
    ASSERT_EQ(node->at("input_names").size(), 2u);
    ASSERT_EQ(node->at("output_names").size(), 1u);
    if (!previous.empty()) {
      EXPECT_EQ(node->at("input_names")[0], previous);
    }
    previous = node->at("output_names")[0].get<std::string>();
    const auto& output = tensors.at(previous);
    EXPECT_EQ(output.at("dims").get<std::vector<int64_t>>(), shape);
    if (spec.input_count > 2) {
      EXPECT_EQ(output.at("data_type").get<uint32_t>(), static_cast<uint32_t>(QNN_DATATYPE_FLOAT_32));
    }
  }
  // The >2-input quantized lowering must connect its float accumulation to Q.
  if (spec.input_count > 2) {
    const nlohmann::json* quantize = nullptr;
    for (const auto& node : graph.at("graph").at("nodes")) {
      if (node.at("type") == "Quantize" && node.at("input_names")[0] == previous) {
        ASSERT_EQ(quantize, nullptr);
        quantize = &node;
      }
    }
    ASSERT_NE(quantize, nullptr);
    const auto& output = tensors.at(quantize->at("output_names")[0].get<std::string>());
    EXPECT_EQ(output.at("data_type").get<uint32_t>(), static_cast<uint32_t>(
                                                          spec.uint16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8));
    EXPECT_EQ(output.at("dims").get<std::vector<int64_t>>(), shape);
  }
}

}  // namespace

class QnnSnapshot_SimpleOp_Session_SumTest : public QnnHTPBackendTests,
                                             public ::testing::WithParamInterface<SimpleSumSpec> {};

TEST_P(QnnSnapshot_SimpleOp_Session_SumTest, Case) {
  const auto& spec = GetParam();
  auto options = MakeSumProviderOptions();
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  const auto model = spec.uint16 ? BuildSumQDQSessionModel<uint16_t>(spec)
                                 : BuildSumQDQSessionModel<uint8_t>(spec);
  AssertSessionSnapshotJson(model, options, spec.opset, spec.name, "", [&spec](const nlohmann::json& graph) { AssertSumGraph(graph, spec); }, __FILE__);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_SimpleOp_Session_SumTest, ::testing::ValuesIn(kSimpleSumSpecs),
    [](const ::testing::TestParamInfo<SimpleSumSpec>& i) { return std::string(i.param.name); });

class QnnSnapshot_Abs_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Abs_SessionTest, QDQU8_Legacy) {
  const auto& spec = kAbsQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Abs", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Abs", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Abs_SessionTest, QDQU16_Legacy) {
  const auto& spec = kAbsQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildUnaryFp32Model("Abs", spec),
                                                    BuildUnaryQDQModel<uint16_t>("Abs", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Abs_SessionTest, QDQU8_ZeroAndSignedValues) {
  const auto& spec = kAbsQDQU8ZeroAndSignedValuesSpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Abs", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Abs", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Neg_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Neg_SessionTest, QDQU8_Legacy) {
  const auto& spec = kNegQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Neg", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Neg", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Sign_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Sign_SessionTest, QDQU8_Legacy) {
  const auto& spec = kSignQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Sign", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Sign", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Sign_SessionTest, QDQU16_Legacy) {
  const auto& spec = kSignQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildUnaryFp32Model("Sign", spec),
                                                    BuildUnaryQDQModel<uint16_t>("Sign", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Round_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Round_SessionTest, QDQU8_Legacy) {
  const auto& spec = kRoundQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Round", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Round", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Ceil_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Ceil_SessionTest, QDQU8_Legacy) {
  const auto& spec = kCeilQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Ceil", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Ceil", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Ceil_SessionTest, QDQU16_Legacy) {
  const auto& spec = kCeilQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildUnaryFp32Model("Ceil", spec),
                                                    BuildUnaryQDQModel<uint16_t>("Ceil", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Floor_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Floor_SessionTest, QDQU8_Legacy) {
  const auto& spec = kFloorQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Floor", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Floor", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Exp_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Exp_SessionTest, QDQU8_Legacy) {
  const auto& spec = kExpQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Exp", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Exp", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Log_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Log_SessionTest, QDQU8_Legacy) {
  const auto& spec = kLogQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Log", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Log", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Log_SessionTest, QDQU16_Legacy) {
  const auto& spec = kLogQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildUnaryFp32Model("Log", spec),
                                                    BuildUnaryQDQModel<uint16_t>("Log", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Sqrt_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Sqrt_SessionTest, QDQU8_Legacy) {
  const auto& spec = kSqrtQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildUnaryFp32Model("Sqrt", spec),
                                                   BuildUnaryQDQModel<uint8_t>("Sqrt", spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeUnaryQDQProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertUnaryQDQGraph(graph, spec, *output_params); }, __FILE__);
}

namespace {

GetTestModelFn BuildDepthToSpaceQDQU8ConvSessionModel(const DepthToSpaceSpec& spec) {
  return [build = BuildDepthToSpaceQDQU8ConvModel(spec)](ModelTestBuilder& builder) {
    // Identity Conv and shuffle preserve the legacy input extrema [0, 32].
    std::vector<QuantParams<uint8_t>> qparams{{32.f / 255.f, 0}};
    build(builder, qparams);
  };
}

}  // namespace

class QnnSnapshot_DepthToSpace_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_DepthToSpace_SessionTest, ConvQuantizedInputCrdU8) {
  const auto& spec = kDepthToSpaceConvQuantizedInputCrdU8;
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  AssertSessionSnapshotJson(BuildDepthToSpaceQDQU8ConvSessionModel(spec), options, spec.opset, spec.golden_name, "session_snapshot/builder/opbuilder/simple_g07", [&](const nlohmann::json& graph) { AssertDepthToSpaceQuantizedProducerGraph(graph, spec); }, __FILE__);
}

}  // namespace test
}  // namespace onnxruntime
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "test/providers/qnn/test_support/builder/opbuilder/simple/atan_asin_sin_cos_utils.h"

namespace onnxruntime::test {
namespace {

template <typename QuantType>
void RunUnaryQDQSessionSnapshot(const std::string& onnx_op, const char* qnn_op, int opset,
                                const TestInputDef<float>& input, const char* golden) {
  std::unique_ptr<ModelAndBuilder> reference;
  CreateModelInMemory(reference, BuildUnaryFp32Model(onnx_op, input), opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(reference->model_data, "unary_qdq_snapshot_reference", reference->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  std::vector<QuantParams<QuantType>> output_params{
      GetDataQuantParams<QuantType>({outputs[0].GetTensorData<float>(), info.GetElementCount()})};
  QuantParams<QuantType> observed_output{};
  const auto build_qdq = BuildUnaryQDQModel(onnx_op, input, observed_output);
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [&](ModelTestBuilder& builder) { build_qdq(builder, output_params); }, opset);

  QnnScopedTempDir dump;
  ProviderOptions options{{"backend_type", "htp"},
                          {"offload_graph_io_quantization", "0"},
                          {"dump_json_qnn_graph", "1"},
                          {"json_qnn_graph_dir", dump.path().string()}};
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model->model_data, golden, options, ExpectedEPNodeAssignment::All));
  nlohmann::json graph;
  ASSERT_NO_FATAL_FAILURE(ReadUnaryQDQGraph(dump.path(), qnn_op, graph));
  ASSERT_NO_FATAL_FAILURE(AssertUnaryQDQGraph(graph, qnn_op, GetTestInputQuantParams<QuantType>(input), observed_output));
  NormalizeQnnJSONGraph(graph);
  CompareOrWriteGolden(graph.dump(2) + "\n", golden, DeriveGoldenSubdirFromFile(__FILE__), "Session-snapshot");
}

}  // namespace

class QnnSnapshot_SimpleOp_Session_G06Test : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_SimpleOp_Session_G06Test, AtanQDQU8) {
  RunUnaryQDQSessionSnapshot<uint8_t>("Atan", QNN_OP_ELEMENT_WISE_ATAN, kAtanOpset, MakeAtanInput(), "AtanQDQU8");
}

TEST_F(QnnSnapshot_SimpleOp_Session_G06Test, AtanQDQU16) {
  RunUnaryQDQSessionSnapshot<uint16_t>("Atan", QNN_OP_ELEMENT_WISE_ATAN, kAtanOpset, MakeAtanInput(), "AtanQDQU16");
}

TEST_F(QnnSnapshot_SimpleOp_Session_G06Test, AsinQDQU8) {
  RunUnaryQDQSessionSnapshot<uint8_t>("Asin", QNN_OP_ELEMENT_WISE_ASIN, kAsinOpset, MakeAsinInput(), "AsinQDQU8");
}

TEST_F(QnnSnapshot_SimpleOp_Session_G06Test, SinQDQU8) {
  RunUnaryQDQSessionSnapshot<uint8_t>("Sin", QNN_OP_ELEMENT_WISE_SIN, kSinOpset, MakeSinInput(), "SinQDQU8");
}

TEST_F(QnnSnapshot_SimpleOp_Session_G06Test, CosQDQU8) {
  RunUnaryQDQSessionSnapshot<uint8_t>("Cos", QNN_OP_ELEMENT_WISE_COS, kCosOpset, MakeCosInput(false), "CosQDQU8");
}

TEST_F(QnnSnapshot_SimpleOp_Session_G06Test, CosQDQU8InaccurateFixed) {
  RunUnaryQDQSessionSnapshot<uint8_t>("Cos", QNN_OP_ELEMENT_WISE_COS, kCosOpset, MakeCosInput(true),
                                      "CosQDQU8InaccurateFixed");
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
