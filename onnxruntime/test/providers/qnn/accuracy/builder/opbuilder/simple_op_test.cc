// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <string>
#include "gtest/gtest.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"

namespace onnxruntime {
namespace test {

class QnnAcc_SimpleOp_Accuracy_SumTest : public QnnHTPBackendTests,
                                         public ::testing::WithParamInterface<SimpleSumSpec> {};

TEST_P(QnnAcc_SimpleOp_Accuracy_SumTest, Case) {
  const auto& spec = GetParam();
  const auto options = SimpleSumProviderOptions();
  if (spec.uint16) {
    TestQDQModelAccuracy(BuildSimpleSumF32(spec), BuildSimpleSumQDQ<uint16_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  } else {
    TestQDQModelAccuracy(BuildSimpleSumF32(spec), BuildSimpleSumQDQ<uint8_t>(spec),
                         options, spec.opset, ExpectedEPNodeAssignment::All);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_SimpleOp_Accuracy_SumTest, ::testing::ValuesIn(kSimpleSumSpecs),
    [](const ::testing::TestParamInfo<SimpleSumSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <algorithm>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/test_support/builder/opbuilder/simple/depthtospace_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/spacetodepth_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {
namespace {

void AssertShuffleInputData(const ModelTestBuilder& builder, const char* input_name,
                            const TestInputDef<float>& definition) {
  const auto feed = builder.feeds_.find(input_name);
  ASSERT_NE(feed, builder.feeds_.end()) << input_name;
  const auto shape = feed->second.GetTensorTypeAndShapeInfo();
  EXPECT_EQ(shape.GetShape(), definition.GetShape());
  const auto& expected = definition.GetRawData();
  ASSERT_EQ(shape.GetElementCount(), expected.size());
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), feed->second.GetTensorData<float>()));
}

void AssertShuffleQDQConnectivity(const nlohmann::json& json, const char* op) {
  const auto& nodes = json.at("graph").at("nodes");
  const auto find_node = [&](const char* type, const char* edge_field = nullptr,
                             const std::string& edge = std::string{}) -> const nlohmann::json* {
    const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const auto& node) {
      if (node.at("type") != type) return false;
      if (!edge_field) return true;
      const auto& edges = node.at(edge_field);
      return std::find(edges.begin(), edges.end(), edge) != edges.end();
    });
    return it == nodes.end() ? nullptr : &*it;
  };
  const auto* shuffle = find_node(op);
  ASSERT_NE(shuffle, nullptr);
  const auto input = shuffle->at("input_names").at(0).get<std::string>();
  const auto output = shuffle->at("output_names").at(0).get<std::string>();
  const auto* before = find_node(QNN_OP_TRANSPOSE, "output_names", input);
  const auto* after = find_node(QNN_OP_TRANSPOSE, "input_names", output);
  ASSERT_NE(before, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_EQ(before->at("input_names").size(), 1u);
  EXPECT_EQ(after->at("output_names").size(), 1u);
  auto assert_perm = [](const nlohmann::json& transpose, const std::vector<uint32_t>& permutation) {
    const auto& perm = transpose.at("tensor_params").at(QNN_OP_TRANSPOSE_PARAM_PERM);
    ASSERT_EQ(perm.size(), 1u);
    EXPECT_EQ(perm.begin()->at("data"), permutation);
  };
  assert_perm(*before, {0, 2, 3, 1});
  assert_perm(*after, {0, 3, 1, 2});
  const auto quantized = before->at("input_names").at(0).get<std::string>();
  const auto dequantize_input = after->at("output_names").at(0).get<std::string>();
  const auto* q = find_node(QNN_OP_QUANTIZE, "output_names", quantized);
  const auto* dq = find_node(QNN_OP_DEQUANTIZE, "input_names", dequantize_input);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(dq, nullptr);
  AssertQnnGraphNode(*q, QNN_OP_QUANTIZE, {"quant_input_defs_0"}, {quantized});
  AssertQnnGraphNode(*dq, QNN_OP_DEQUANTIZE, {dequantize_input}, {"qdq_out_dq_out"});
}

template <typename QType, typename GraphAssertion>
void RunShuffleQDQAccuracy(int opset, const TestInputDef<float>& input, const GetTestModelFn& build_fp32,
                           const GetTestQDQModelFn<QType>& build_qdq, const char* fp32_feed, const char* qdq_feed,
                           GraphAssertion assert_graph) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto diagnostics = environment.dump_json() ? environment.CreateTestcaseDirs() : std::filesystem::path{};
  ScopedQnnGraphDump dump;
  ASSERT_NO_FATAL_FAILURE(dump.InitializeGraphDump(options, "qnn_shuffle_accuracy_", diagnostics));
  const auto expected_input = GetTestInputQuantParams<QType>(input);
  // A shuffle and the identity Conv preserve the input extrema.
  const auto expected_output = GetDataQuantParams<QType>(gsl::span<const float>(input.GetRawData()));
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    dump.AssertCurrentGraph([&](const nlohmann::json& graph) {
      constexpr auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
      assert_graph(graph, dtype, expected_input, expected_output);
    });
  };
  const GetTestModelFn fp32 = [&](ModelTestBuilder& builder) {
    build_fp32(builder);
    AssertShuffleInputData(builder, fp32_feed, input);
  };
  const GetTestQDQModelFn<QType> qdq = [&](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params.front().scale, expected_output.scale);
    EXPECT_EQ(params.front().zero_point, expected_output.zero_point);
    build_qdq(builder, params);
    AssertShuffleInputData(builder, qdq_feed, input);
  };
  TestQDQModelAccuracy(fp32, qdq, options, opset, ExpectedEPNodeAssignment::All,
                       QDQTolerance{}, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &checker);
}

template <typename QType>
void RunDepthToSpaceQDQAccuracy(const DepthToSpaceSpec& spec) {
  const auto input = MakeDepthToSpaceInput();
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      test::MakeAttribute("blocksize", kDepthToSpaceBlock), test::MakeAttribute("mode", spec.mode)};
  RunShuffleQDQAccuracy<QType>(spec.opset, input,
                               BuildOpTestCase<float>("DepthToSpace_node", "DepthToSpace", {input}, {}, attrs),
                               BuildQDQOpTestCase<QType>("DepthToSpace_node", "DepthToSpace", {input}, {}, attrs,
                                                         kOnnxDomain, std::is_same_v<QType, uint16_t>),
                               "input_defs_1_0", "quant_input_defs_0", [&](const nlohmann::json& graph, uint32_t dtype, auto input_qp, auto output_qp) {
                                 ASSERT_NO_FATAL_FAILURE(AssertDepthToSpaceGraph(graph, spec, dtype, false,
                                                                                 input_qp.scale, -static_cast<int32_t>(input_qp.zero_point),
                                                                                 output_qp.scale, -static_cast<int32_t>(output_qp.zero_point)));
                                 AssertShuffleQDQConnectivity(graph, QNN_OP_DEPTH_TO_SPACE);
                               });
}

template <typename QType>
void RunSpaceToDepthQDQAccuracy(const SpaceToDepthSpec& spec) {
  const auto input = MakeSpaceToDepthInput(spec);
  const std::vector<ONNX_NAMESPACE::AttributeProto> attrs{test::MakeAttribute("blocksize", spec.block_size)};
  RunShuffleQDQAccuracy<QType>(spec.opset, input,
                               BuildOpTestCase<float>("SpaceToDepth_node", "SpaceToDepth", {input}, {}, attrs),
                               BuildQDQOpTestCase<QType>("SpaceToDepth_node", "SpaceToDepth", {input}, {}, attrs,
                                                         kOnnxDomain, std::is_same_v<QType, uint16_t>),
                               "input_defs_1_0", "quant_input_defs_0", [&](const nlohmann::json& graph, uint32_t dtype, auto input_qp, auto output_qp) {
                                 ASSERT_NO_FATAL_FAILURE(AssertSpaceToDepthGraph(graph, spec, dtype, false,
                                                                                 input_qp.scale, -static_cast<int32_t>(input_qp.zero_point),
                                                                                 output_qp.scale, -static_cast<int32_t>(output_qp.zero_point)));
                                 AssertShuffleQDQConnectivity(graph, QNN_OP_SPACE_TO_DEPTH);
                               });
}

GetTestModelFn BuildDepthToSpaceFp32ConvModel(const DepthToSpaceSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    MakeTestInput<float>(builder, "X", MakeDepthToSpaceInput());
    AppendDepthToSpaceIdentityConv(builder, "X", "C");
    builder.AddNode("Shuffle", "DepthToSpace", {"C"}, {"Y"}, kOnnxDomain,
                    {test::MakeAttribute("blocksize", kDepthToSpaceBlock), test::MakeAttribute("mode", spec.mode)});
    builder.MakeOutput("Y");
  };
}

}  // namespace

class QnnAcc_DepthToSpace_AccuracyTest : public QnnHTPBackendTests {};
class QnnAcc_SpaceToDepth_AccuracyTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, QDQU8Crd) {
  RunDepthToSpaceQDQAccuracy<uint8_t>(kDepthToSpaceQDQU8Crd);
}

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, QDQU16Crd) {
  RunDepthToSpaceQDQAccuracy<uint16_t>(kDepthToSpaceQDQU16Crd);
}

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, QDQU8Dcr) {
  RunDepthToSpaceQDQAccuracy<uint8_t>(kDepthToSpaceQDQU8Dcr);
}

TEST_F(QnnAcc_DepthToSpace_AccuracyTest, ConvQuantizedInputCrdU8) {
  const auto& spec = kDepthToSpaceConvQuantizedInputCrdU8;
  RunShuffleQDQAccuracy<uint8_t>(spec.opset, MakeDepthToSpaceInput(), BuildDepthToSpaceFp32ConvModel(spec),
                                 BuildDepthToSpaceQDQU8ConvModel(spec), "X", "X",
                                 [&](const nlohmann::json& graph, uint32_t, QuantParams<uint8_t>, QuantParams<uint8_t>) {
                                   AssertDepthToSpaceQuantizedProducerGraph(graph, spec);
                                 });
}

TEST_F(QnnAcc_SpaceToDepth_AccuracyTest, QDQU8Block2) {
  RunSpaceToDepthQDQAccuracy<uint8_t>(kSpaceToDepthQDQU8Block2);
}

TEST_F(QnnAcc_SpaceToDepth_AccuracyTest, QDQU16Block2) {
  RunSpaceToDepthQDQAccuracy<uint16_t>(kSpaceToDepthQDQU16Block2);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
