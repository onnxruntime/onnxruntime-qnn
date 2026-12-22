// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_utils.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <cstring>
#include <memory>
#include <type_traits>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#endif

namespace onnxruntime {
namespace test {

namespace {
// Exact executable literals/opsets from nonzero_test.cc, in source order.
// QDQ scale is fixed by legacy setup; it is not derived from the input range.
inline const std::vector<NonZeroSpec>& GetNonZeroParitySpecs() {
  static const std::vector<NonZeroSpec> specs{
      {"NonZero_1D_Float", NonZeroInputKind::Float, {5}, {0, 1, 0, 2, 0}, {}, 11, 2},
      {"NonZero_2D_Float", NonZeroInputKind::Float, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 11, 3},
      {"NonZero_2D_QDQ_Uint8", NonZeroInputKind::QdqU8, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 11, 3},
      {"NonZero_2D_QDQ_Uint16", NonZeroInputKind::QdqU16, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 21, 3},
      {"NonZero_2D_Bool", NonZeroInputKind::Bool, {2, 3}, {}, {true, false, true, false, true, false}, 11, 3},
      {"NonZero_3D_Bool", NonZeroInputKind::Bool, {2, 2, 3}, {}, {true, false, true, false, true, false, true, true, false, false, false, true}, 11, 6},
      {"NonZero_3D_Bool_All_False", NonZeroInputKind::Bool, {2, 2, 3}, {}, {false, false, false, false, false, false, false, false, false, false, false, false}, 11, 0},
      {"NonZero_AllNonZero", NonZeroInputKind::Float, {2, 2}, {1, 2, 3, 4}, {}, 11, 4},
      {"NonZero_AllZero", NonZeroInputKind::Float, {2, 2}, {0, 0, 0, 0}, {}, 11, 0},
  };
  return specs;
}

inline const NonZeroSpec& GetNonZeroSignedZeroSpec() {
  static const NonZeroSpec spec{
      "NonZero_NegativeAndSignedZero", NonZeroInputKind::Float, {5}, {-1.0f, -0.0f, 2.0f, 0.0f, 3.0f}, {}, 11, 3};
  return spec;
}
inline const NonZeroSpec& GetNonZeroGatherSpec() {
  static const NonZeroSpec spec{
      "NonZero_Gather_1D_Int32", NonZeroInputKind::Float, {5}, {1, 2, 3, 4, 5}, {}, 13, 5};
  return spec;
}

// Gather's shared-index scenario preserves the complete legacy graph. NonZero has one immediate Reshape
// consumer; the later Cast's int32 indices fan out to two Gather nodes.
inline void BuildNonZeroGatherModel(ModelTestBuilder& builder) {
  const auto& spec = GetNonZeroGatherSpec();
  MakeTestInput<float>(builder, "mask", TestInputDef<float>(spec.input_shape, false, spec.float_data));
  builder.AddNode("nonzero_node", "NonZero", {"mask"}, {"nonzero_out"}, kOnnxDomain);
  builder.MakeOutput<int64_t>("nonzero_out", std::vector<int64_t>{1, 5});
  builder.Make1DInitializer<int64_t>("reshape_shape", {5});
  builder.AddNode("reshape_node", "Reshape", {"nonzero_out", "reshape_shape"}, {"indices_i64"}, kOnnxDomain);
  builder.AddNode("cast_node", "Cast", {"indices_i64"}, {"indices_i32"}, kOnnxDomain,
                  {MakeAttribute("to", int64_t{ONNX_NAMESPACE::TensorProto_DataType_INT32})});
  builder.MakeInitializer<int32_t>("data1", {5}, {10, 20, 30, 40, 50});
  builder.AddNode("gather_node1", "Gather", {"data1", "indices_i32"}, {"output1"}, kOnnxDomain,
                  {MakeAttribute("axis", int64_t{0})});
  builder.MakeOutput<int32_t>("output1", std::vector<int64_t>{5});
  builder.MakeInitializer<int32_t>("data2", {5}, {100, 200, 300, 400, 500});
  builder.AddNode("gather_node2", "Gather", {"data2", "indices_i32"}, {"output2"}, kOnnxDomain,
                  {MakeAttribute("axis", int64_t{0})});
  builder.MakeOutput<int32_t>("output2", std::vector<int64_t>{5});
}

inline void AssertNonZeroGatherGraph(const nlohmann::json& json) {
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroScenarioGraph(json, GetNonZeroGatherSpec(), "mask", "nonzero_out"));
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto* gather1 = GetNonZeroGraphNode(nodes, "Gather", "", "output1");
  const auto* gather2 = GetNonZeroGraphNode(nodes, "Gather", "", "output2");
  ASSERT_NE(gather1, nullptr);
  ASSERT_NE(gather2, nullptr);
  ASSERT_EQ(gather1->at("input_names").size(), 2u);
  ASSERT_EQ(gather2->at("input_names").size(), 2u);
  const auto indices = gather1->at("input_names").at(1).get<std::string>();
  EXPECT_EQ(gather2->at("input_names").at(1), indices);
  AssertQnnGraphNode(*gather1, "Gather", {"data1", indices}, {"output1"});
  AssertQnnGraphNode(*gather2, "Gather", {"data2", indices}, {"output2"});
  AssertQnnGraphTensor(tensors.at(indices), {5}, QNN_DATATYPE_INT_32);
  const auto* cast = GetNonZeroGraphNode(nodes, "Cast", "", indices);
  ASSERT_NE(cast, nullptr);
  ASSERT_EQ(cast->at("input_names").size(), 1u);
  const auto reshaped = cast->at("input_names").at(0).get<std::string>();
  // Internal INT64 ONNX values are represented as INT32 on HTP. Because
  // nonzero_out is also a graph output, ProcessInt64Tensors inserts the
  // consumer's INT64 -> INT32 bridge before Reshape.
  AssertQnnGraphTensor(tensors.at(reshaped), {5}, QNN_DATATYPE_INT_32);
  const auto* reshape = GetNonZeroGraphNode(nodes, "Reshape", "", reshaped);
  ASSERT_NE(reshape, nullptr);
  ASSERT_EQ(reshape->at("input_names").size(), 1u);
  const auto reshape_input = reshape->at("input_names").at(0).get<std::string>();
  AssertQnnGraphNode(*reshape, "Reshape", {reshape_input}, {reshaped});
  AssertQnnGraphTensor(tensors.at(reshape_input), {1, 5}, QNN_DATATYPE_INT_32);
  const auto* input_cast = GetNonZeroGraphNode(nodes, "Cast", "nonzero_out", reshape_input);
  ASSERT_NE(input_cast, nullptr);
  AssertQnnGraphNode(*input_cast, "Cast", {"nonzero_out"}, {reshape_input});
  for (const auto* gather : {gather1, gather2}) {
    const auto& axis = gather->at("scalar_params").at("axis");
    ASSERT_EQ(axis.size(), 1u);
    EXPECT_EQ(axis.begin().value(), 0);
  }
  for (const auto* name : {"data1", "data2"}) {
    AssertQnnGraphTensor(tensors.at(name), {5}, QNN_DATATYPE_INT_32);
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_STATIC);
  }
  for (const auto* name : {"output1", "output2"}) {
    AssertQnnGraphTensor(tensors.at(name), {5}, QNN_DATATYPE_INT_32);
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_APP_READ);
  }
}

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
std::vector<NonZeroSpec> GetNonZeroSessionSpecs() {
  std::vector<NonZeroSpec> result;
  for (const auto& spec : GetNonZeroParitySpecs()) {
    if ((spec.kind == NonZeroInputKind::QdqU8 || spec.kind == NonZeroInputKind::QdqU16)) result.push_back(spec);
  }
  return result;
}

std::vector<NonZeroSpec> GetNonZeroSnapshotSpecs() {
  std::vector<NonZeroSpec> result;
  for (const auto& spec : GetNonZeroParitySpecs()) {
    if ((spec.kind != NonZeroInputKind::QdqU8 && spec.kind != NonZeroInputKind::QdqU16)) result.push_back(spec);
  }
  return result;
}
#endif
}  // namespace

// Accuracy: standalone numerical and graph contracts

// NonZero needs a variable-width CPU oracle: ordinary VerifyOutput requires
// equal shapes and cannot compare QNN's fixed-capacity padded indices.
// Keep the legacy inference/skip chain; add shape/dtype/padding assertions and
// a structural hook so an Accuracy fallback also defends its graph contract.
void RunNonZeroAccuracy(const NonZeroSpec& spec, const GetTestModelFn& build_model,
                        const std::function<void(const nlohmann::json&)>& check_graph,
                        std::vector<Ort::Value>& expected, std::vector<Ort::Value>& actual,
                        size_t output_count = 1, bool skip_fp16_on_linux_arm64 = true) {
  auto options = MakeNonZeroProviderOptions();
  ModelTestBuilder helper;
  build_model(helper);
  if (skip_fp16_on_linux_arm64) {
    // Preserve the broad legacy default for bool and QDQ as well as float.
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  }
  const std::unordered_map<std::string, int> domain_to_version{{"", spec.opset}, {kMSDomain, 1}};
  for (const auto& [domain, version] : domain_to_version) {
    auto* opset = helper.model_.add_opset_import();
    opset->set_domain(domain);
    opset->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  ASSERT_TRUE(helper.model_.SerializeToString(&model_data));

  std::filesystem::path directory;
  if (check_graph) {
    const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    directory = std::filesystem::temp_directory_path() / ("qnn_nonzero_accuracy_" + slot);
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = directory.string();
  }
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      if (!directory.empty()) {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
      }
    }
  } cleanup{directory};
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" &&
          entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps.front());
    ASSERT_TRUE(stream.good());
    nlohmann::json graph;
    stream >> graph;
    ASSERT_NO_FATAL_FAILURE(check_graph(graph));
  };

  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model_data, "NonZero_CPU", helper.feeds_, expected));
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model_data, "NonZero_QNN", options, ExpectedEPNodeAssignment::All,
                                         helper.feeds_, actual,
                                         ORT_LOGGING_LEVEL_ERROR, {}, std::nullopt,
                                         check_graph ? &checker : nullptr));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  ASSERT_EQ(expected.size(), output_count);
  ASSERT_EQ(actual.size(), output_count);
  const auto expected_info = expected[0].GetTensorTypeAndShapeInfo();
  const auto actual_info = actual[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(expected_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  ASSERT_EQ(actual_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  const auto exp_shape = expected_info.GetShape();
  const auto act_shape = actual_info.GetShape();
  const auto rank = static_cast<int64_t>(spec.input_shape.size());
  ASSERT_EQ(exp_shape, (std::vector<int64_t>{rank, spec.nonzero_count}));
  ASSERT_EQ(act_shape, (std::vector<int64_t>{rank, ComputeNonZeroOutputCapacity(spec)}));
  const auto* exp_data = expected[0].GetTensorData<int64_t>();
  const auto* act_data = actual[0].GetTensorData<int64_t>();
  for (int64_t row = 0; row < rank; ++row) {
    for (int64_t col = 0; col < spec.nonzero_count; ++col) {
      EXPECT_EQ(exp_data[row * exp_shape[1] + col], act_data[row * act_shape[1] + col])
          << "Index mismatch at [" << row << ", " << col << "]";
    }
    // Enhancement: the legacy all-zero comparison executes no value checks.
    for (int64_t col = spec.nonzero_count; col < act_shape[1]; ++col) {
      EXPECT_EQ(act_data[row * act_shape[1] + col], int64_t{-1})
          << "NonZero padding must be -1 at [" << row << ", " << col << "]";
    }
  }
}

class QnnAcc_NonZero_AccuracyTest : public QnnHTPBackendTests,
                                    public ::testing::WithParamInterface<NonZeroSpec> {};

TEST_P(QnnAcc_NonZero_AccuracyTest, Case) {
  const auto& spec = GetParam();
  std::vector<Ort::Value> expected, actual;
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  RunNonZeroAccuracy(spec, BuildNonZeroModel(spec), check, expected, actual);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnAcc_NonZero_AccuracyTest, ::testing::ValuesIn(GetNonZeroParitySpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

class QnnAcc_NonZero_Accuracy_EnhancementTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_NonZero_Accuracy_EnhancementTest, NonZero_NegativeAndSignedZero) {
  const auto& spec = GetNonZeroSignedZeroSpec();
  std::vector<Ort::Value> expected, actual;
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  ASSERT_NO_FATAL_FAILURE(RunNonZeroAccuracy(spec, BuildNonZeroModel(spec), check, expected, actual));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  const auto* indices = actual[0].GetTensorData<int64_t>();
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(indices[1], 2);
  EXPECT_EQ(indices[2], 4);
}

// Accuracy: legacy NonZero Gather composition

class QnnAcc_NonZero_Accuracy_GatherTest : public QnnHTPBackendTests {};

TEST_F(QnnAcc_NonZero_Accuracy_GatherTest, NonZero_Gather_1D_Int32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  std::vector<Ort::Value> expected, actual;
  ASSERT_NO_FATAL_FAILURE(RunNonZeroAccuracy(GetNonZeroGatherSpec(), BuildNonZeroGatherModel,
                                             AssertNonZeroGatherGraph, expected, actual, 3,
                                             /*skip_fp16_on_linux_arm64=*/false));
  if (::testing::Test::HasFailure() || ::testing::Test::IsSkipped()) return;
  const std::vector<std::vector<int32_t>> values{{10, 20, 30, 40, 50}, {100, 200, 300, 400, 500}};
  for (size_t output = 1; output < 3; ++output) {
    const auto expected_info = expected[output].GetTensorTypeAndShapeInfo();
    const auto actual_info = actual[output].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(expected_info.GetShape(), (std::vector<int64_t>{5}));
    ASSERT_EQ(actual_info.GetShape(), expected_info.GetShape());
    ASSERT_EQ(expected_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    ASSERT_EQ(actual_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    const auto* exp_data = expected[output].GetTensorData<int32_t>();
    const auto* act_data = actual[output].GetTensorData<int32_t>();
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(act_data[i], exp_data[i]) << "Gather output " << output << " index " << i;
      EXPECT_EQ(act_data[i], values[output - 1][i]);
    }
  }
}

// Component: translation and consumer validation

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

void InstallNonZeroGraphStubs(OpBuilderTestContext& ctx) {
  g_mock_init_reg.clear();
  InstallFakeGraphApiStubs(ctx.stub_ort_api);
  SetupMockInitRegistryStubs(ctx);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  ctx.qnn_validator_interface.backendValidateOpConfig = ctx.qnn_interface.backendValidateOpConfig;
}

void AssertNonZeroFp16Translation(bool graph_output) {
  int context_token{};
  OpBuilderTestContext ctx;
  InstallNonZeroGraphStubs(ctx);
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**,
                                     Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
    return QNN_TENSOR_NO_ERROR;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
    return QNN_GRAPH_NO_ERROR;
  };
  // The native-output test translates only NonZero. Do not register a fictitious
  // downstream graph output: ComposeQnnGraph requires every graph I/O tensor.
  auto wrapper = MakeSnapshotWrapper(ctx, {"X"}, graph_output ? std::vector<std::string>{"Y"} : std::vector<std::string>{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token),
                                      "nonzero_component"));
  auto input = MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, std::vector<int64_t>{2, 3});
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2, 6});
  auto node = MakeMockNodeUnit("NonZero", {input}, {output}, "nonzero_node", "", 11);
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroTranslation(wrapper->GetQnnJSONGraph(), "X", "Y", {2, 3},
                                                   QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_16, graph_output));
  EXPECT_EQ(wrapper->GetQnnJSONGraph().at("graph").at("nodes").size(), graph_output ? 3u : 2u);
}

// Only NonZero is translated. The legal consumers' metadata lets its actual
// IsOpSupported path inspect every immediate consumer without a live backend.
void AssertNonZeroConsumerSupport(bool include_unsupported) {
  OpBuilderTestContext ctx;
  InstallNonZeroGraphStubs(ctx);
  ctx.input_info.names = {"X"};
  ctx.input_info.indices = {{"X", 0}};
  ctx.output_info.names = {"Y"};
  ctx.output_info.indices = {{"Y", 0}};
  FakeValueInfo input{"X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {5}};
  FakeValueInfo output{"Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, 5}};
  FakeValueInfo shape{"reshape_shape", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}};
  MockInitSpec shape_spec;
  shape_spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  shape_spec.dims = {1};
  const int64_t reshape_dimension = 5;
  shape_spec.raw_bytes.resize(sizeof(reshape_dimension));
  std::memcpy(shape_spec.raw_bytes.data(), &reshape_dimension, sizeof(reshape_dimension));
  g_mock_init_reg.Add("reshape_shape", std::move(shape_spec));
  FakeValueInfo reshaped{"reshaped", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {5}};
  FakeValueInfo other{"other", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                      include_unsupported ? std::vector<int64_t>{1, 5} : std::vector<int64_t>{5, 1}};
  FakeNode nonzero{"nonzero_node", "NonZero", "", 11, {&input}, {&output}};
  FakeNode reshape{"reshape_node", "Reshape", "", 13, {&output, &shape}, {&reshaped}};
  FakeNode consumer{"other_node", include_unsupported ? "Identity" : "Transpose", "", 13, {&output}, {&other}};
  output.producer = &nonzero;
  output.consumers = {&reshape, &consumer};
  // The initializer registry's type-info stubs only describe registry values.
  // Construct the node with the maintained fake graph API so X/Y keep their
  // real metadata, as MakeMockNodeUnit does. The wrapper retains the registry.
  OrtApi node_api{};
  InstallFakeGraphApiStubs(node_api);
  OrtGlobalApiOverride node_api_guard(&node_api);
  OrtNodeUnit node(nonzero.AsNode(), node_api);
  ASSERT_EQ(node.Inputs().size(), 1u);
  ASSERT_EQ(node.Outputs().size(), 1u);
  ASSERT_TRUE(node.Inputs()[0].shape.has_value());
  ASSERT_TRUE(node.Outputs()[0].shape.has_value());
  ASSERT_EQ(*node.Inputs()[0].shape, (std::vector<int64_t>{5}));
  ASSERT_EQ(*node.Outputs()[0].shape, (std::vector<int64_t>{1, 5}));
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  ASSERT_EQ(node.GetOutputNodes(ctx.stub_ort_api).size(), 2u);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  if (include_unsupported) {
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(std::string(status.GetErrorMessage()).find("consumer op 'Identity'"), std::string::npos);
    EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("Y"));
  } else {
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_TRUE(wrapper->IsQnnTensorWrapperExist("Y"));
    EXPECT_EQ(wrapper->GetQnnTensorWrapper("Y").GetTensorDims(), (std::vector<uint32_t>{1, 5}));
  }
}

}  // namespace

// Backend profile is HTP, but rejection occurs at the static-shape boundary,
// before runtime/backend validation. No graph or numerical partner is needed;
// the unchanged legacy case retains its session/CPU-fallback checks.
TEST(QnnUnit_NonZero_OpBuilderTest, NonZero_DynamicOutputShape_Negative) {
  OpBuilderTestContext ctx;
  InstallNonZeroGraphStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  auto input = MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 3});
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{2, -1});
  auto node = MakeMockNodeUnit("NonZero", {input}, {output}, "nonzero_node", "", 11);
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find("output shape must be static"), std::string::npos);
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("X"));
  EXPECT_FALSE(wrapper->IsQnnTensorWrapperExist("Y"));
}

TEST(QnnUnit_NonZero_OpBuilderTest, Fp16InputHasNoExtraInputCast) {
  AssertNonZeroFp16Translation(true);
}

TEST(QnnUnit_NonZero_OpBuilderTest, NativeIndicesAreInt32WithoutGraphOutputCast) {
  AssertNonZeroFp16Translation(false);
}

TEST(QnnUnit_NonZero_OpBuilderTest, AcceptsMultipleAllowedConsumers) {
  AssertNonZeroConsumerSupport(false);
}

TEST(QnnUnit_NonZero_OpBuilderTest, RejectsUnsupportedConsumerAmongMultipleConsumers) {
  AssertNonZeroConsumerSupport(true);
}

#endif  // non-minimal internal-symbol build

// Snapshot: standalone local translation

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

namespace {

void RunNonZeroSnapshot(const NonZeroSpec& spec) {
  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"X"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto dtype = spec.kind == NonZeroInputKind::Bool ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  auto input = MakeMockIODef("X", dtype, spec.input_shape);
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                              std::vector<int64_t>{static_cast<int64_t>(spec.input_shape.size()), ComputeNonZeroOutputCapacity(spec)});
  auto unit = MakeMockNodeUnit("NonZero", {input}, {output}, "nonzero_node", "", spec.opset);
  const auto* builder = qnn::GetOpBuilder("NonZero");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertNonZeroScenarioGraph(wrapper->GetQnnJSONGraph(), spec));
  // NonZero -> Transpose -> output Cast; float additionally needs an input Cast.
  EXPECT_EQ(wrapper->GetQnnJSONGraph().at("graph").at("nodes").size(), spec.kind == NonZeroInputKind::Bool ? 3u : 4u);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/nonzero");
}

}  // namespace

class QnnSnapshot_NonZero_OpBuilderTest : public ::testing::TestWithParam<NonZeroSpec> {};
TEST_P(QnnSnapshot_NonZero_OpBuilderTest, Case) { RunNonZeroSnapshot(GetParam()); }
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_NonZero_OpBuilderTest, ::testing::ValuesIn(GetNonZeroSnapshotSpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

class QnnSnapshot_NonZero_OpBuilder_EnhancementTest : public ::testing::Test {};
TEST_F(QnnSnapshot_NonZero_OpBuilder_EnhancementTest, NonZero_NegativeAndSignedZero) {
  RunNonZeroSnapshot(GetNonZeroSignedZeroSpec());
}

#endif  // non-minimal internal-symbol build

// Session Snapshot: QDQ selection representatives

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

namespace {

void RunNonZeroSessionSnapshot(const NonZeroSpec& spec) {
  auto options = MakeNonZeroProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto check = [&spec](const nlohmann::json& graph) { AssertNonZeroScenarioGraph(graph, spec); };
  AssertSessionSnapshotJson(BuildNonZeroModel(spec), options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/nonzero", check);
}

}  // namespace

class QnnSnapshot_NonZero_SessionTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<NonZeroSpec> {};

TEST_P(QnnSnapshot_NonZero_SessionTest, Case) {
  RunNonZeroSessionSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_NonZero_SessionTest, ::testing::ValuesIn(GetNonZeroSessionSpecs()),
    [](const ::testing::TestParamInfo<NonZeroSpec>& info) { return std::string(info.param.name); });

#endif  // non-minimal internal-symbol build on legacy HTP platforms

// Session Snapshot: cross-node exported indices and Gather bridges

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

class QnnSnapshot_NonZero_Session_GatherTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_NonZero_Session_GatherTest, NonZero_Gather_1D_Int32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto& spec = GetNonZeroGatherSpec();
  AssertSessionSnapshotJson(BuildNonZeroGatherModel, MakeNonZeroProviderOptions(), spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/gather", AssertNonZeroGatherGraph);
}

#endif  // non-minimal internal-symbol build on legacy HTP platforms

}  // namespace test
}  // namespace onnxruntime
