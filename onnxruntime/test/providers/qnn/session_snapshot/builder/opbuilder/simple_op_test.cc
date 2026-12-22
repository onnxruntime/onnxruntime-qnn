// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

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

}  // namespace test
}  // namespace onnxruntime
#endif

// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <filesystem>
#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/softplus_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/hardsigmoid_utils.h"

namespace onnxruntime::test {
namespace {
inline GetTestModelFn BuildHardSigmoidQDQU16SessionModel(const HardSigmoidSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    std::vector<QuantParams<uint16_t>> params{MakeHardSigmoidOutputQuantParams<uint16_t>(spec)};
    BuildHardSigmoidQDQU16Model(spec)(builder, params);
  };
}
inline GetTestModelFn BuildSoftplusQDQU8SessionModel(const SoftplusSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    std::vector<QuantParams<uint8_t>> params{MakeSoftplusOutputQuantParams<uint8_t>(spec)};
    BuildSoftplusQDQU8Model(spec)(builder, params);
  };
}
void RunSoftplusQDQU8SessionSnapshot(const SoftplusSpec& spec) {
  auto options = MakeSoftplusProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  const auto model = BuildSoftplusQDQU8SessionModel(spec);
  AssertSessionSnapshotJson(model, options, spec.opset, spec.name, "", [&spec](const nlohmann::json& graph) { AssertSoftplusGraph(graph, spec); }, __FILE__);
}
void RunHardSigmoidFp32SessionSnapshot(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
#if defined(_WIN32)
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  const auto model = BuildHardSigmoidFp32Model(spec);
  AssertSessionSnapshotJson(model, options, spec.opset, spec.name, "", [&spec](const nlohmann::json& graph) { AssertHardSigmoidGraph(graph, spec); }, __FILE__);
}
void RunHardSigmoidQDQU16SessionSnapshot(const HardSigmoidSpec& spec) {
  auto options = MakeHardSigmoidProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  const auto model = BuildHardSigmoidQDQU16SessionModel(spec);
  AssertSessionSnapshotJson(model, options, spec.opset, spec.name, "", [&spec](const nlohmann::json& graph) { AssertHardSigmoidGraph(graph, spec); }, __FILE__);
}
}  // namespace
class QnnSnapshot_SimpleOp_Session_G04Test : public QnnHTPBackendTests {};
TEST_F(QnnSnapshot_SimpleOp_Session_G04Test, NeuronOpType_Softplus) {
  RunSoftplusQDQU8SessionSnapshot(GetSoftplusSpec("NeuronOpType_Softplus"));
}
TEST_F(QnnSnapshot_SimpleOp_Session_G04Test, HardSigmoidMul_QU16_ScaleOverride) {
  RunHardSigmoidQDQU16SessionSnapshot(GetHardSigmoidSpec("HardSigmoidMul_QU16_ScaleOverride"));
}
TEST_F(QnnSnapshot_SimpleOp_Session_G04Test, UnaryOp_HardSigmoid_FP32_as_FP16_Rank3Defaults) {
  RunHardSigmoidFp32SessionSnapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP32_as_FP16_Rank3Defaults"));
}
TEST_F(QnnSnapshot_SimpleOp_Session_G04Test, UnaryOp_HardSigmoid_FP32_as_FP16_Rank4CustomAttrs) {
  RunHardSigmoidFp32SessionSnapshot(GetHardSigmoidSpec("UnaryOp_HardSigmoid_FP32_as_FP16_Rank4CustomAttrs"));
}
}  // namespace onnxruntime::test
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && (defined(__linux__) || (defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))))
#include <cmath>
#include "test/providers/qnn/test_support/builder/opbuilder/simple/gelu_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
namespace onnxruntime::test {
namespace {
void RunGeluRank3SessionSnapshot(const GeluRank3Spec& spec) {
  AssertSessionSnapshotJson(BuildGeluRank3Model(spec), MakeGeluRank3ProviderOptions(), 21, spec.name, "", [&spec](const nlohmann::json& graph) { AssertGeluRank3Graph(graph, spec); }, __FILE__, {{"session.disable_cpu_ep_fallback", "1"}}, [&spec](const Ort::Session& session) { AssertGeluSessionOutputs(session, spec); });
}
}  // namespace
class QnnSnapshot_SimpleOp_Session_G04IrGeluTest : public QnnIrGeluHtpBackendTests {};
TEST_F(QnnSnapshot_SimpleOp_Session_G04IrGeluTest, Rank3GeluWithTransposeConsumerIsFlattened) { RunGeluRank3SessionSnapshot(kGeluRank3WithTransposeSpec); }
TEST_F(QnnSnapshot_SimpleOp_Session_G04IrGeluTest, Rank3GeluWithoutTransposeConsumerIsNotFlattened) { RunGeluRank3SessionSnapshot(kGeluRank3WithoutTransposeSpec); }
}  // namespace onnxruntime::test
#endif
