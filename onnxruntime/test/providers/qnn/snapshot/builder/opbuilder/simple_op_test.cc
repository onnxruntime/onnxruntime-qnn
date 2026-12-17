// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "QnnOpDef.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/and_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/not_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/or_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/xor_specs.h"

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
void RunBooleanSnapshot(const Spec& spec, const std::string& op, const std::string& qnn_op) {
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder(op);
  ASSERT_NE(builder, nullptr);
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << QnnHtpBackendLibraryName() << " not available";

  std::vector<std::string> input_names;
  std::vector<OrtNodeUnitIODef> inputs;
  for (size_t i = 0; i < spec.input_shapes.size(); ++i) {
    input_names.push_back("input_defs_1_" + std::to_string(i));
    inputs.push_back(MakeMockIODef(input_names.back(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
                                   spec.input_shapes[i]));
  }
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, input_names, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.output_shape);
  auto node = MakeMockNodeUnit(op, inputs, {output}, op + "_node", "", spec.opset);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  CheckBooleanGraph(wrapper->GetQnnJSONGraph().at("graph"), spec, qnn_op);
  for (const auto& name : input_names) EXPECT_FALSE(wrapper->GetQnnTensorWrapper(name).GetQnnQuantParams().IsQuantized());
  EXPECT_FALSE(wrapper->GetQnnTensorWrapper("Y").GetQnnQuantParams().IsQuantized());
  AssertSnapshotJson(*wrapper, op + "_" + spec.name);
}

}  // namespace

class QnnSnapshot_Not_OpBuilderTest : public ::testing::TestWithParam<NotSpec> {};
TEST_P(QnnSnapshot_Not_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "Not", QNN_OP_ELEMENT_WISE_NOT); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_Not_OpBuilderTest, ::testing::ValuesIn(kNotSpecs),
                         [](const ::testing::TestParamInfo<NotSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_And_OpBuilderTest : public ::testing::TestWithParam<AndSpec> {};
TEST_P(QnnSnapshot_And_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "And", QNN_OP_ELEMENT_WISE_AND); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_And_OpBuilderTest, ::testing::ValuesIn(kAndSpecs),
                         [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_Xor_OpBuilderTest : public ::testing::TestWithParam<XorSpec> {};
TEST_P(QnnSnapshot_Xor_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "Xor", QNN_OP_ELEMENT_WISE_XOR); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_Xor_OpBuilderTest, ::testing::ValuesIn(kXorSpecs),
                         [](const ::testing::TestParamInfo<XorSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_Or_OpBuilderTest : public ::testing::TestWithParam<OrSpec> {};
TEST_P(QnnSnapshot_Or_OpBuilderTest, Case) { RunBooleanSnapshot(GetParam(), "Or", QNN_OP_ELEMENT_WISE_OR); }
INSTANTIATE_TEST_SUITE_P(, QnnSnapshot_Or_OpBuilderTest, ::testing::ValuesIn(kOrSpecs),
                         [](const ::testing::TestParamInfo<OrSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_LeakyRelu_OpBuilderTest : public ::testing::TestWithParam<LeakyReluSpec> {};

TEST_P(QnnSnapshot_LeakyRelu_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto node = MakeLeakyReluNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"data"}, {"output"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("LeakyRelu");
  ASSERT_NE(builder, nullptr);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));

  AssertLeakyReluGraph(wrapper->GetQnnJSONGraph(), spec);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/leakyrelu");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_LeakyRelu_OpBuilderTest, ::testing::ValuesIn(kLeakyReluSpecs),
    [](const ::testing::TestParamInfo<LeakyReluSpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
