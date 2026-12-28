// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/abs_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/neg_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sign_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/round_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/ceil_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/floor_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/exp_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/log_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sqrt_utils.h"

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
  const auto model = BuildQDQSessionModel<uint8_t>(BuildAbsFp32Model(spec),
                                                   BuildAbsQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeAbsProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertAbsQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Abs_SessionTest, QDQU16_Legacy) {
  const auto& spec = kAbsQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildAbsFp32Model(spec),
                                                    BuildAbsQDQModel<uint16_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeAbsProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertAbsQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Abs_SessionTest, QDQU8_ZeroAndSignedValues) {
  const auto& spec = kAbsQDQU8ZeroAndSignedValuesSpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildAbsFp32Model(spec),
                                                   BuildAbsQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeAbsProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertAbsQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Neg_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Neg_SessionTest, QDQU8_Legacy) {
  const auto& spec = kNegQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildNegFp32Model(spec),
                                                   BuildNegQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeNegProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertNegQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Sign_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Sign_SessionTest, QDQU8_Legacy) {
  const auto& spec = kSignQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildSignFp32Model(spec),
                                                   BuildSignQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeSignProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertSignQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Sign_SessionTest, QDQU16_Legacy) {
  const auto& spec = kSignQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildSignFp32Model(spec),
                                                    BuildSignQDQModel<uint16_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeSignProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertSignQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Round_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Round_SessionTest, QDQU8_Legacy) {
  const auto& spec = kRoundQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildRoundFp32Model(spec),
                                                   BuildRoundQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeRoundProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertRoundQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Ceil_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Ceil_SessionTest, QDQU8_Legacy) {
  const auto& spec = kCeilQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildCeilFp32Model(spec),
                                                   BuildCeilQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeCeilProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertCeilQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Ceil_SessionTest, QDQU16_Legacy) {
  const auto& spec = kCeilQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildCeilFp32Model(spec),
                                                    BuildCeilQDQModel<uint16_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeCeilProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertCeilQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Floor_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Floor_SessionTest, QDQU8_Legacy) {
  const auto& spec = kFloorQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildFloorFp32Model(spec),
                                                   BuildFloorQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeFloorProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertFloorQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Exp_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Exp_SessionTest, QDQU8_Legacy) {
  const auto& spec = kExpQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildExpFp32Model(spec),
                                                   BuildExpQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeExpProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertExpQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Log_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Log_SessionTest, QDQU8_Legacy) {
  const auto& spec = kLogQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildLogFp32Model(spec),
                                                   BuildLogQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeLogProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertLogQDQGraph(graph, spec, *output_params); }, __FILE__);
}

TEST_F(QnnSnapshot_Log_SessionTest, QDQU16_Legacy) {
  const auto& spec = kLogQDQU16LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint16_t>>>();
  const auto model = BuildQDQSessionModel<uint16_t>(BuildLogFp32Model(spec),
                                                    BuildLogQDQModel<uint16_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeLogProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertLogQDQGraph(graph, spec, *output_params); }, __FILE__);
}

class QnnSnapshot_Sqrt_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Sqrt_SessionTest, QDQU8_Legacy) {
  const auto& spec = kSqrtQDQU8LegacySpec;
  auto output_params = std::make_shared<std::vector<QuantParams<uint8_t>>>();
  const auto model = BuildQDQSessionModel<uint8_t>(BuildSqrtFp32Model(spec),
                                                   BuildSqrtQDQModel<uint8_t>(spec, output_params), spec.opset);
  AssertSessionSnapshotJson(model, MakeSqrtProviderOptions(), spec.opset, spec.golden_basename, "session_snapshot/builder/opbuilder/simple_op", [&spec = spec, &output_params](const nlohmann::json& graph) { AssertSqrtQDQGraph(graph, spec, *output_params); }, __FILE__);
}

}  // namespace test
}  // namespace onnxruntime
#endif
