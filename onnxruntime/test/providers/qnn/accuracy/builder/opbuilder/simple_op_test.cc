// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "QnnOpDef.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/and_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/not_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/or_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/xor_specs.h"

#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_utils.h"
#endif

namespace onnxruntime::test {
namespace {

template <typename Spec>
void CheckBooleanGraph(const nlohmann::json& graph, const Spec& spec, const std::string& qnn_op) {
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  std::vector<std::string> inputs;
  for (size_t i = 0; i < spec.input_shapes.size(); ++i) inputs.push_back("input_defs_1_" + std::to_string(i));
  AssertQnnGraphNode(nodes.begin().value(), qnn_op, inputs, {"Y"});
  const auto& tensors = graph.at("tensors");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = tensors.at(inputs[i]);
    AssertQnnGraphTensor(tensor, spec.input_shapes[i], static_cast<uint32_t>(QNN_DATATYPE_BOOL_8));
    EXPECT_EQ(tensor.at("type"), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_WRITE));
  }
  const auto& output = tensors.at("Y");
  AssertQnnGraphTensor(output, spec.output_shape, static_cast<uint32_t>(QNN_DATATYPE_BOOL_8));
  EXPECT_EQ(output.at("type"), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_READ));
}

template <typename Spec>
void RunBooleanAccuracy(const Spec& spec, const std::string& op, const std::string& qnn_op) {
  std::vector<TestInputDef<bool>> inputs;
  for (size_t i = 0; i < spec.input_shapes.size(); ++i) {
    inputs.emplace_back(spec.input_shapes[i], false, spec.input_data[i]);
  }
  const auto model = BuildOpTestCase<bool>(op + "_node", op, inputs, {}, {});
  ProviderOptions options{{"backend_type", "htp"}};
  // Dump options add a structural oracle without changing legacy input, precision,
  // quantization, assignment or the broad Linux ARM64 <=v68 helper skip.
  QnnScopedTempDir scoped_dump_dir;
  const auto& dump_dir = scoped_dump_dir.path();
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = dump_dir.string();
  const std::function<void(const Ort::Session&)> check_graph = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dump_dir)) {
      if (entry.path().extension() == ".json" &&
          entry.path().stem().string().find("_tensor_log") == std::string::npos) files.push_back(entry.path());
    }
    ASSERT_EQ(files.size(), 1u) << dump_dir;
    std::ifstream stream(files.front());
    const auto graph = nlohmann::json::parse(stream);
    CheckBooleanGraph(graph.at("graph"), spec, qnn_op);
  };
  // BOOL output verification uses exact equality; the legacy configured 1e-5
  // absolute tolerance is preserved and is unused by the Boolean verifier.
  RunQnnModelTest(model, options, spec.opset,
                  EPVerificationParams{ExpectedEPNodeAssignment::All,
                                       ElementwiseAbsoluteVerifier(1e-5f), &check_graph});
}

}  // namespace

class QnnAcc_Not_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<NotSpec> {};
TEST_P(QnnAcc_Not_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "Not", QNN_OP_ELEMENT_WISE_NOT); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_Not_AccuracyTest, ::testing::ValuesIn(kNotSpecs),
                         [](const ::testing::TestParamInfo<NotSpec>& info) { return std::string(info.param.name); });

class QnnAcc_And_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<AndSpec> {};
TEST_P(QnnAcc_And_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "And", QNN_OP_ELEMENT_WISE_AND); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_And_AccuracyTest, ::testing::ValuesIn(kAndSpecs),
                         [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

class QnnAcc_Xor_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<XorSpec> {};
TEST_P(QnnAcc_Xor_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "Xor", QNN_OP_ELEMENT_WISE_XOR); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_Xor_AccuracyTest, ::testing::ValuesIn(kXorSpecs),
                         [](const ::testing::TestParamInfo<XorSpec>& info) { return std::string(info.param.name); });

class QnnAcc_Or_AccuracyTest : public QnnHTPBackendTests, public ::testing::WithParamInterface<OrSpec> {};
TEST_P(QnnAcc_Or_AccuracyTest, Case) { RunBooleanAccuracy(GetParam(), "Or", QNN_OP_ELEMENT_WISE_OR); }
INSTANTIATE_TEST_SUITE_P(, QnnAcc_Or_AccuracyTest, ::testing::ValuesIn(kOrSpecs),
                         [](const ::testing::TestParamInfo<OrSpec>& info) { return std::string(info.param.name); });

#if defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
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
#endif

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
