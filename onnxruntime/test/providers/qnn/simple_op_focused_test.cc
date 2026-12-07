// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Focused counterpart of simple_op_test.cc. Keep operator-local catalogs and
// their tier sections here as additional simple-op scenarios are migrated.
#if !defined(ORT_MINIMAL_BUILD)

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#endif

#include "test/providers/qnn/qnn_test_utils.h"
#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_test_windows_compat.h"
#endif

namespace onnxruntime {
namespace test {
namespace {
namespace and_test {

// Snapshot and Accuracy use the same stable name and graph/input specification.
// And-7 (used by opset 17) accepts bool tensors with multidirectional broadcasting.
struct AndSpec {
  const char* name;
  std::vector<int64_t> lhs_shape;
  std::vector<bool> lhs_data;
  std::vector<int64_t> rhs_shape;
  std::vector<bool> rhs_data;
  bool rhs_initializer;
  std::vector<int64_t> output_shape;
  int opset;
};

const std::vector<AndSpec> kAndSpecs = {
    // Exact BinaryOp_And4D setup: the historical name actually describes rank 2.
    {"BinaryOp_And4D",
     {1, 4},
     {false, false, true, true},
     {1, 4},
     {false, true, false, true},
     false,
     {1, 4},
     17},
    // Both operands broadcast: neither operand alone has the output shape.
    {"And_Bool_Rank4_MultidirectionalBroadcast",
     {1, 2, 1, 4},
     {false, false, true, true, true, true, false, false},
     {1, 1, 2, 1},
     {false, true},
     false,
     {1, 2, 2, 4},
     17},
    {"And_Bool_Rank2_StaticRhs",
     {1, 4},
     {false, false, true, true},
     {1, 4},
     {false, true, false, true},
     true,
     {1, 4},
     17},
};

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

// The initializer registry belongs to this translation unit. Component and
// Snapshot use the same registry and setup here.

inline void RegisterAndInitializers(const AndSpec& spec, OpBuilderTestContext& ctx) {
  g_mock_init_reg.clear();
  SetupMockInitRegistryStubs(ctx);
  if (spec.rhs_initializer) {
    MockInitSpec initializer;
    initializer.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    initializer.dims = spec.rhs_shape;
    for (bool value : spec.rhs_data) {
      initializer.raw_bytes.push_back(static_cast<uint8_t>(value));
    }
    g_mock_init_reg.Add("input_defs_1_1", std::move(initializer));
  }
}

inline std::vector<std::string> AndGraphInputNames(const AndSpec& spec) {
  return spec.rhs_initializer ? std::vector<std::string>{"input_defs_1_0"}
                              : std::vector<std::string>{"input_defs_1_0", "input_defs_1_1"};
}

inline MockNodeUnit MakeAndNodeUnit(const AndSpec& spec) {
  return MakeMockNodeUnit(
      "And",
      {MakeMockIODef("input_defs_1_0", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.lhs_shape),
       MakeMockIODef("input_defs_1_1", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.rhs_shape)},
      {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.output_shape)},
      "And_node", "", /*since_version=*/7);
}

inline void AssertAndTensor(const qnn::QnnTensorWrapper& tensor,
                            Qnn_TensorType_t type,
                            const std::vector<int64_t>& shape) {
  EXPECT_EQ(tensor.GetTensorType(), type);
  EXPECT_EQ(tensor.GetTensorDataType(), QNN_DATATYPE_BOOL_8);
  std::vector<uint32_t> expected_dims;
  expected_dims.reserve(shape.size());
  for (int64_t dimension : shape) {
    ASSERT_GE(dimension, 0);
    ASSERT_LE(dimension, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()));
    expected_dims.push_back(static_cast<uint32_t>(dimension));
  }
  EXPECT_EQ(tensor.GetTensorDims(), expected_dims);
  EXPECT_FALSE(tensor.GetQnnQuantParams().IsQuantized());
}

inline void AssertAndTensors(const qnn::QnnModelWrapper& wrapper, const AndSpec& spec) {
  const auto& tensors = wrapper.GetModelTensorsMap();
  ASSERT_EQ(tensors.size(), 3u);
  ASSERT_EQ(tensors.count("input_defs_1_0"), 1u);
  ASSERT_EQ(tensors.count("input_defs_1_1"), 1u);
  ASSERT_EQ(tensors.count("Y"), 1u);
  AssertAndTensor(tensors.at("input_defs_1_0"), QNN_TENSOR_TYPE_APP_WRITE, spec.lhs_shape);
  AssertAndTensor(tensors.at("input_defs_1_1"),
                  spec.rhs_initializer ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE,
                  spec.rhs_shape);
  AssertAndTensor(tensors.at("Y"), QNN_TENSOR_TYPE_APP_READ, spec.output_shape);
  if (spec.rhs_initializer) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensors.at("input_defs_1_1").GetQnnTensor());
    ASSERT_EQ(buffer.dataSize, spec.rhs_data.size());
    ASSERT_NE(buffer.data, nullptr);
    const auto* bytes = static_cast<const uint8_t*>(buffer.data);
    for (size_t i = 0; i < spec.rhs_data.size(); ++i) {
      EXPECT_EQ(bytes[i], static_cast<uint8_t>(spec.rhs_data[i])) << "Initializer element " << i;
    }
  }
}

inline void AssertAndGraph(const nlohmann::json& graph, const qnn::QnnModelWrapper& wrapper) {
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto& op = nodes.begin().value();
  EXPECT_EQ(op.at("type"), QNN_OP_ELEMENT_WISE_AND);
  EXPECT_EQ(op.at("package"), QNN_OP_PACKAGE_NAME_QTI_AISW);
  EXPECT_EQ(op.at("input_names"), (std::vector<std::string>{"input_defs_1_0", "input_defs_1_1"}));
  EXPECT_EQ(op.at("output_names"), (std::vector<std::string>{"Y"}));
  EXPECT_TRUE(op.at("scalar_params").empty());
  EXPECT_TRUE(op.at("tensor_params").empty());
  ASSERT_EQ(graph.at("tensors").size(), 3u);
  for (const auto& [name, tensor] : wrapper.GetModelTensorsMap()) {
    const auto& json_tensor = graph.at("tensors").at(name);
    EXPECT_EQ(json_tensor.at("data_type"), QNN_DATATYPE_BOOL_8);
    EXPECT_EQ(json_tensor.at("dims"), tensor.GetTensorDims());
    EXPECT_EQ(json_tensor.at("type"), tensor.GetTensorType());
    EXPECT_EQ(json_tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(json_tensor.at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
  }
}

// Capture the actual config at the backend boundary, rather than inferring node
// emission from tensor existence. This stub checks metadata, not SDK support.
qnn::utils::QnnJSONGraph g_validated_graph;
size_t g_validation_calls = 0;

Qnn_ErrorHandle_t CaptureAndValidation(Qnn_BackendHandle_t, Qnn_OpConfig_t config) {
  ++g_validation_calls;
  EXPECT_EQ(config.version, QNN_OPCONFIG_VERSION_1);
  if (config.version != QNN_OPCONFIG_VERSION_1) return QNN_COMMON_ERROR_GENERAL;
  EXPECT_EQ(config.v1.numOfInputs, 2u);
  EXPECT_EQ(config.v1.numOfOutputs, 1u);
  EXPECT_EQ(config.v1.numOfParams, 0u);
  if (config.v1.numOfInputs != 2 || config.v1.numOfOutputs != 1 ||
      config.v1.numOfParams != 0 || !config.v1.inputTensors || !config.v1.outputTensors) {
    return QNN_COMMON_ERROR_GENERAL;
  }
  qnn::QnnOpConfigWrapper copied(
      config.v1.name, config.v1.packageName, config.v1.typeName,
      std::vector<Qnn_Tensor_t>(config.v1.inputTensors, config.v1.inputTensors + config.v1.numOfInputs),
      std::vector<Qnn_Tensor_t>(config.v1.outputTensors, config.v1.outputTensors + config.v1.numOfOutputs), {});
  g_validated_graph.AddOp(copied);
  return QNN_SUCCESS;
}

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

}  // namespace and_test
}  // namespace

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

// And Component: backend-boundary metadata validation.
class QnnUnit_And_ComponentTest : public ::testing::TestWithParam<and_test::AndSpec> {};

TEST_P(QnnUnit_And_ComponentTest, ValidatesBoolTensorContract) {
  const and_test::AndSpec& spec = GetParam();
  const auto* builder = qnn::GetOpBuilder("And");
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  and_test::RegisterAndInitializers(spec, ctx);
  and_test::g_validation_calls = 0;
  and_test::g_validated_graph = qnn::utils::QnnJSONGraph();
  ctx.qnn_interface.backendValidateOpConfig = and_test::CaptureAndValidation;
  auto wrapper = MakeSnapshotWrapper(ctx, and_test::AndGraphInputNames(spec), {"Y"});
  auto node = and_test::MakeAndNodeUnit(spec);
  auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(and_test::g_validation_calls, 1u);
  ASSERT_NO_FATAL_FAILURE(and_test::AssertAndTensors(*wrapper, spec));
  and_test::AssertAndGraph(and_test::g_validated_graph.Finalize().at("graph"), *wrapper);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_And_ComponentTest, ::testing::ValuesIn(and_test::kAndSpecs),
    [](const ::testing::TestParamInfo<and_test::AndSpec>& info) { return std::string(info.param.name); });

// And Snapshot: connected graph and tensor contracts before golden handling.
class QnnSnapshot_And_OpBuilderTest : public ::testing::TestWithParam<and_test::AndSpec> {};

TEST_P(QnnSnapshot_And_OpBuilderTest, Case) {
  // Canonical direct OpBuilder goldens use the Linux x86 HTP simulator.
  // Preserve the existing runtime skips; an additional target graph/golden
  // tuple needs separate qualification. Accuracy owns hardware numerics and
  // legacy helper skips, independently of these graph-only profile gates.
  QNN_SKIP_TEST_ON_WINDOWS("Direct OpBuilder snapshots require the Linux x86 HTP simulator");
  QNN_SKIP_TEST_ON_AARCH64("Direct OpBuilder snapshots require the Linux x86 HTP simulator");
  const and_test::AndSpec& spec = GetParam();
  const auto* builder = qnn::GetOpBuilder("And");
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  and_test::RegisterAndInitializers(spec, ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP simulator is not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, and_test::AndGraphInputNames(spec), {"Y"});
  ASSERT_NE(wrapper, nullptr);
  auto node = and_test::MakeAndNodeUnit(spec);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_NO_FATAL_FAILURE(and_test::AssertAndTensors(*wrapper, spec));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(and_test::AssertAndGraph(wrapper->GetQnnJSONGraph().at("graph"), *wrapper));
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/and");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_And_OpBuilderTest, ::testing::ValuesIn(and_test::kAndSpecs),
    [](const ::testing::TestParamInfo<and_test::AndSpec>& info) { return std::string(info.param.name); });

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

// Match the legacy And architecture clause independently of internal symbols.
#if QNN_EP_ENABLE_ACCURACY_TESTS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

// And Accuracy: unchanged fixed bool inputs, helper skips and exact oracle.
class QnnAcc_And_AccuracyTest : public QnnHTPBackendTests,
                                public ::testing::WithParamInterface<and_test::AndSpec> {};

TEST_P(QnnAcc_And_AccuracyTest, Case) {
  const and_test::AndSpec& spec = GetParam();
  const auto build = BuildOpTestCase<bool>(
      "And_node", "And",
      {TestInputDef<bool>(spec.lhs_shape, false, spec.lhs_data),
       TestInputDef<bool>(spec.rhs_shape, spec.rhs_initializer, spec.rhs_data)},
      {}, {}, kOnnxDomain);
  // Keep legacy options, fixture and RunQnnModelTest defaults, including its
  // broad Linux ARM64/v68 gate. Bool output comparison is exact (EXPECT_EQ);
  // ElementwiseAbsoluteVerifier's float tolerance does not apply to bool.
  EPVerificationParams verification{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)};
  // Also prove nonempty assignment to And itself; All alone can be vacuous.
  const auto graph_verifier = CreateEPNodeAssignmentVerifier("QNNExecutionProvider", {"And_node"});
  verification.graph_verifier = &graph_verifier;
  RunQnnModelTest(build, {{"backend_type", "htp"}}, spec.opset, verification);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_And_AccuracyTest, ::testing::ValuesIn(and_test::kAndSpecs),
    [](const ::testing::TestParamInfo<and_test::AndSpec>& info) { return std::string(info.param.name); });

#endif  // QNN_EP_ENABLE_ACCURACY_TESTS && legacy architecture clause

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
