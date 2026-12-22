// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "gtest/gtest.h"
#include "QnnOpDef.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/leakyrelu_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/max_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/min_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/spacetodepth_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_specs.h"

namespace onnxruntime {
namespace test {

namespace {

// Fixture-local adapter; operator definitions remain in their own specs headers.
struct SimpleFoldSpec {
  const char* name;
  const char* op;
  size_t input_count;
  bool broadcast;
  bool int64;
};

// Preserve the original cross-op scenario order and suite/case identities.
const std::vector<SimpleFoldSpec> kSimpleFoldSpecs = [] {
  std::vector<SimpleFoldSpec> specs;
  for (const auto& spec : kSimpleSumFoldSpecs) {
    specs.push_back({spec.name, spec.op, spec.input_count, spec.broadcast, spec.int64});
  }
  for (const auto& spec : kSimpleMaxFoldSpecs) {
    specs.push_back({spec.name, spec.op, spec.input_count, spec.broadcast, spec.int64});
  }
  for (const auto& spec : kSimpleMinFoldSpecs) {
    specs.push_back({spec.name, spec.op, spec.input_count, spec.broadcast, spec.int64});
  }
  return specs;
}();

void InstallGraphStubs(OpBuilderTestContext& ctx) {
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                     const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return static_cast<Qnn_ErrorHandle_t>(QNN_GRAPH_NO_ERROR);
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) {
    return static_cast<Qnn_ErrorHandle_t>(QNN_TENSOR_NO_ERROR);
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) {
    return static_cast<Qnn_ErrorHandle_t>(QNN_GRAPH_NO_ERROR);
  };
}

void InitializeGraph(OpBuilderTestContext& ctx, qnn::QnnModelWrapper& wrapper) {
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  const auto context = reinterpret_cast<Qnn_ContextHandle_t>(&ctx.fake_graph_sentinel_);
  ASSERT_TRUE(wrapper.CreateQnnGraph(*ctx.graph_emitter, context, "simple_component"));
}

void AssertPrecisionConversionGraph(qnn::QnnModelWrapper& wrapper) {
  ASSERT_TRUE(wrapper.ComposeQnnGraph(true));
  const auto& graph = wrapper.GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 3u);
  const nlohmann::json* input_convert = nullptr;
  const nlohmann::json* add = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") == "ElementWiseAdd") {
      ASSERT_EQ(add, nullptr);
      add = &node;
    } else {
      EXPECT_EQ(node.at("type"), "Convert");
      if (node.at("input_names")[0] == "in0") {
        ASSERT_EQ(input_convert, nullptr);
        input_convert = &node;
      }
    }
  }
  ASSERT_NE(input_convert, nullptr);
  ASSERT_NE(add, nullptr);
  const auto wide_input = input_convert->at("output_names")[0].get<std::string>();
  EXPECT_EQ(add->at("input_names").get<std::vector<std::string>>(),
            (std::vector<std::string>{wide_input, "in1"}));
  const auto wide_output = add->at("output_names")[0].get<std::string>();
  const nlohmann::json* output_convert = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") == "Convert" && node.at("input_names")[0] == wide_output) {
      ASSERT_EQ(output_convert, nullptr);
      output_convert = &node;
    }
  }
  ASSERT_NE(output_convert, nullptr);
  EXPECT_EQ(output_convert->at("output_names").get<std::vector<std::string>>(),
            (std::vector<std::string>{"add_out"}));
  for (const auto& name : {wide_input, wide_output}) {
    EXPECT_EQ(graph.at("tensors").at(name).at("data_type").get<uint32_t>(),
              static_cast<uint32_t>(QNN_DATATYPE_UFIXED_POINT_16));
    EXPECT_EQ(graph.at("tensors").at(name).at("dims").get<std::vector<int64_t>>(),
              (std::vector<int64_t>{1, 4}));
  }
}

}  // namespace

namespace {

// One shared-builder scenario, with backend-specific input order so each
// CPU guard is independently observable. These are translation Components,
// not real-backend numerical support checks.
void RunPrecisionConversionTranslation(qnn::QnnBackendType backend, bool graph_output) {
  const bool htp = backend == qnn::QnnBackendType::HTP;
  g_mock_init_reg.clear();
  auto scale_in0 = g_mock_init_reg.AddScalarFloat("scale_in0", htp ? 0.0335f : 0.00017949f);
  const auto* zp_in0 = htp ? g_mock_init_reg.AddScalarUint8("zp_in0", 114)
                           : g_mock_init_reg.AddScalarUint16("zp_in0", 46009);
  auto scale_in1 = g_mock_init_reg.AddScalarFloat("scale_in1", htp ? 0.00017949f : 0.0335f);
  const auto* zp_in1 = htp ? g_mock_init_reg.AddScalarUint16("zp_in1", 46009)
                           : g_mock_init_reg.AddScalarUint8("zp_in1", 114);
  auto scale_out = g_mock_init_reg.AddScalarFloat("scale_out", 0.04008f);
  auto zp_out = g_mock_init_reg.AddScalarUint8("zp_out", 165);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  InstallGraphStubs(ctx);
  ctx.input_info.names = {"in0", "in1"};
  ctx.input_info.indices = {{"in0", 0}, {"in1", 1}};
  if (graph_output) {
    ctx.output_info.names.push_back("add_out");
    ctx.output_info.indices["add_out"] = 0;
  }
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings, backend);
  ASSERT_NO_FATAL_FAILURE(InitializeGraph(ctx, *wrapper));
  auto in0 = MakeMockQDQIODef("in0", htp ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
                              std::vector<int64_t>{1, 4}, scale_in0, zp_in0);
  auto in1 = MakeMockQDQIODef("in1", htp ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                              std::vector<int64_t>{1, 4}, scale_in1, zp_in1);
  auto out = MakeMockQDQIODef("add_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                              std::vector<int64_t>{1, 4}, scale_out, zp_out);
  // Add's schema version14 represents this legal float Add QDQ boundary.
  auto node = MakeMockQDQNodeUnit("Add", {in0, in1}, {out}, "precision_conversion", "", 14);
  const auto* builder = qnn::GetOpBuilder("Add");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const auto& output = wrapper->GetModelTensorsMap().at("add_out");
  EXPECT_EQ(output.GetTensorType(), graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
  EXPECT_EQ(output.GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  if (htp) {
    AssertPrecisionConversionGraph(*wrapper);
    return;
  }
  // Wide input first: removing input protection would convert in1; removing
  // output protection would narrow the wide native result to U8.
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& nodes = wrapper->GetQnnJSONGraph().at("graph").at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  const auto first = nodes.begin();
  const auto& add = first.value();
  EXPECT_EQ(add.at("type"), "ElementWiseAdd");
  EXPECT_EQ(add.at("input_names").get<std::vector<std::string>>(),
            (std::vector<std::string>{"in0", "in1"}));
  EXPECT_EQ(add.at("output_names").get<std::vector<std::string>>(),
            (std::vector<std::string>{"add_out"}));
  auto AssertPrecisionTensor = [&wrapper](const char* name, Qnn_DataType_t dtype,
                                          Qnn_TensorType_t type, float scale, int32_t offset) {
    const auto& tensor = wrapper->GetModelTensorsMap().at(name);
    EXPECT_EQ(tensor.GetTensorDataType(), dtype);
    EXPECT_EQ(tensor.GetTensorType(), type);
    EXPECT_EQ(tensor.GetTensorDims(), (std::vector<uint32_t>{1, 4}));
    ASSERT_TRUE(tensor.GetQnnQuantParams().IsPerTensor());
    const auto& qp = tensor.GetQnnQuantParams().Get().scaleOffsetEncoding;
    EXPECT_FLOAT_EQ(qp.scale, scale);
    EXPECT_EQ(qp.offset, offset);
  };
  AssertPrecisionTensor("in0", QNN_DATATYPE_UFIXED_POINT_16, QNN_TENSOR_TYPE_APP_WRITE, 0.00017949f, -46009);
  AssertPrecisionTensor("in1", QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_APP_WRITE, 0.0335f, -114);
  AssertPrecisionTensor("add_out", QNN_DATATYPE_UFIXED_POINT_8,
                        graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE, 0.04008f, -165);
}

}  // namespace

// Non-NPU conversion guards belong to SimpleOpBuilder; CPU is the profile
// exercised here. Keep graph/internal scenario names explicit.
class QnnUnit_SimpleOp_ConvertCpuGuardTest : public ::testing::Test,
                                             public ::testing::WithParamInterface<bool> {};

TEST_P(QnnUnit_SimpleOp_ConvertCpuGuardTest, PreservesInputOutputPrecisionWithoutConvert) {
  RunPrecisionConversionTranslation(qnn::QnnBackendType::CPU, GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_SimpleOp_ConvertCpuGuardTest, ::testing::Values(true, false),
    [](const ::testing::TestParamInfo<bool>& i) { return i.param ? "GraphOutput" : "InternalOutput"; });

class QnnUnit_SimpleOp_ConvertGraphTest : public ::testing::Test,
                                          public ::testing::WithParamInterface<bool> {};

TEST_P(QnnUnit_SimpleOp_ConvertGraphTest, HtpInputOutputConnectivity) {
  RunPrecisionConversionTranslation(qnn::QnnBackendType::HTP, GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_SimpleOp_ConvertGraphTest, ::testing::Values(true, false),
    [](const ::testing::TestParamInfo<bool>& i) { return i.param ? "GraphOutput" : "InternalOutput"; });

class QnnUnit_SimpleOp_FoldTest : public ::testing::Test,
                                  public ::testing::WithParamInterface<SimpleFoldSpec> {};

TEST_P(QnnUnit_SimpleOp_FoldTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
  InstallGraphStubs(ctx);
  ctx.output_info.indices["output"] = 0;
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings);
  ASSERT_NO_FATAL_FAILURE(InitializeGraph(ctx, *wrapper));
  std::vector<OrtNodeUnitIODef> inputs;
  const auto dtype = spec.int64 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  for (size_t i = 0; i < spec.input_count; ++i) {
    const auto shape = spec.broadcast ? (i == 0   ? std::vector<int64_t>{2, 3, 4}
                                         : i == 1 ? std::vector<int64_t>{4}
                                                  : std::vector<int64_t>{3, 1})
                                      : std::vector<int64_t>{1, 2, 2, 2};
    const std::string input_name = "input_" + std::to_string(i);
    // Match the legacy graph boundary. A NATIVE int64 tensor is narrowed by
    // QnnTensorWrapper before BaseOpBuilder can emit its graph-input Cast.
    ctx.input_info.indices[input_name] = i;
    ctx.input_info.names.push_back(input_name);
    inputs.push_back(MakeMockIODef(input_name, dtype, shape));
  }
  const auto shape = spec.broadcast ? std::vector<int64_t>{2, 3, 4}
                                    : std::vector<int64_t>{1, 2, 2, 2};
  auto output = MakeMockIODef("output", dtype, shape);
  auto node = MakeMockNodeUnit(spec.op, inputs, {output}, "variadic_fold", "", 13);
  // Assert the fake graph preserved the declared input dtype before checking
  // builder emission; otherwise an int64 case could silently test float inputs.
  ASSERT_EQ(node.Get().Inputs().size(), spec.input_count);
  for (const auto& input : node.Get().Inputs()) {
    EXPECT_EQ(input.type, dtype);
  }
  const auto* builder = qnn::GetOpBuilder(spec.op);
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const std::string type = std::string(spec.op) == "Sum"   ? "ElementWiseAdd"
                           : std::string(spec.op) == "Max" ? "ElementWiseMaximum"
                                                           : "ElementWiseMinimum";
  std::vector<const nlohmann::json*> binary;
  for (const auto& op : graph.at("nodes")) {
    if (op.at("type") == type) binary.push_back(&op);
  }
  ASSERT_EQ(binary.size(), spec.input_count - 1);
  std::set<std::string> expected_inputs;
  for (size_t i = 0; i < spec.input_count; ++i) {
    const std::string name = "input_" + std::to_string(i);
    const auto& input = graph.at("tensors").at(name);
    EXPECT_EQ(input.at("data_type").get<uint32_t>(), static_cast<uint32_t>(
                                                         spec.int64 ? QNN_DATATYPE_INT_64 : QNN_DATATYPE_FLOAT_32));
    EXPECT_EQ(input.at("type").get<uint32_t>(), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_WRITE));
    if (spec.int64) {
      const nlohmann::json* input_cast = nullptr;
      for (const auto& op : graph.at("nodes")) {
        if (op.at("type") == "Cast" && op.at("input_names")[0] == name) {
          ASSERT_EQ(input_cast, nullptr);
          input_cast = &op;
        }
      }
      ASSERT_NE(input_cast, nullptr) << "Every int64 input must feed a Cast";
      const auto cast_name = input_cast->at("output_names")[0].get<std::string>();
      EXPECT_EQ(graph.at("tensors").at(cast_name).at("data_type").get<uint32_t>(),
                static_cast<uint32_t>(QNN_DATATYPE_INT_32));
      expected_inputs.insert(cast_name);
    } else {
      expected_inputs.insert(name);
    }
  }
  std::set<std::string> consumed_inputs;
  std::string previous;
  for (const auto* op : binary) {
    ASSERT_EQ(op->at("input_names").size(), 2u);
    ASSERT_EQ(op->at("output_names").size(), 1u);
    if (!previous.empty()) {
      EXPECT_EQ(op->at("input_names")[0], previous);
    } else {
      consumed_inputs.insert(op->at("input_names")[0].get<std::string>());
    }
    EXPECT_TRUE(consumed_inputs.insert(op->at("input_names")[1].get<std::string>()).second);
    previous = op->at("output_names")[0].get<std::string>();
    const auto& tensor = graph.at("tensors").at(previous);
    EXPECT_EQ(tensor.at("dims").get<std::vector<int64_t>>(), shape);
    EXPECT_EQ(tensor.at("data_type").get<uint32_t>(), static_cast<uint32_t>(
                                                          spec.int64 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32));
  }
  EXPECT_EQ(consumed_inputs, expected_inputs);
  if (spec.int64) {
    const nlohmann::json* cast = nullptr;
    for (const auto& op : graph.at("nodes")) {
      if (op.at("type") == "Cast" && op.at("output_names")[0] == "output") {
        ASSERT_EQ(cast, nullptr);
        cast = &op;
      }
    }
    ASSERT_NE(cast, nullptr);
    EXPECT_EQ(cast->at("input_names")[0], previous);
    const auto& tensor = graph.at("tensors").at("output");
    EXPECT_EQ(tensor.at("data_type").get<uint32_t>(), static_cast<uint32_t>(QNN_DATATYPE_INT_64));
    EXPECT_EQ(tensor.at("dims").get<std::vector<int64_t>>(), shape);
    EXPECT_EQ(tensor.at("type").get<uint32_t>(), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_READ));
  } else {
    EXPECT_EQ(previous, "output");
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_SimpleOp_FoldTest, ::testing::ValuesIn(kSimpleFoldSpecs),
    [](const ::testing::TestParamInfo<SimpleFoldSpec>& i) { return std::string(i.param.name); });

// Preserve the common admission contract exposed by legacy Max/Min: legal
// variadic inputs reach backend validation through IsOpSupported. The callback
// is a stub oracle for the provider boundary, not real-backend support evidence.
class QnnUnit_SimpleOp_AdmissionTest : public ::testing::Test,
                                       public ::testing::WithParamInterface<const char*> {};

TEST_P(QnnUnit_SimpleOp_AdmissionTest, ThreeInt64InputsReachValidation) {
  OpBuilderTestContext ctx;
  std::vector<std::string> validated_types;
  ctx.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&validated_types);
  ctx.qnn_interface.backendValidateOpConfig = [](Qnn_BackendHandle_t handle, Qnn_OpConfig_t config) {
    auto& types = *reinterpret_cast<std::vector<std::string>*>(handle);
    EXPECT_EQ(config.version, QNN_OPCONFIG_VERSION_1);
    EXPECT_EQ(config.v1.numOfInputs, std::string(config.v1.typeName) == "Cast" ? 1u : 2u);
    EXPECT_EQ(config.v1.numOfOutputs, 1u);
    types.emplace_back(config.v1.typeName);
    return static_cast<Qnn_ErrorHandle_t>(QNN_SUCCESS);
  };
  ctx.output_info.indices["output"] = 0;
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings);
  std::vector<OrtNodeUnitIODef> inputs;
  for (size_t i = 0; i < 3; ++i) {
    const std::string input_name = "input_" + std::to_string(i);
    ctx.input_info.indices[input_name] = i;
    ctx.input_info.names.push_back(input_name);
    inputs.push_back(MakeMockIODef(input_name, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                   std::vector<int64_t>{1, 2, 2, 2}));
  }
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                              std::vector<int64_t>{1, 2, 2, 2});
  auto node = MakeMockNodeUnit(GetParam(), inputs, {output}, "variadic_admission", "", 13);
  const auto* builder = qnn::GetOpBuilder(GetParam());
  ASSERT_NE(builder, nullptr);
  const auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const std::string binary_type = std::string(GetParam()) == "Max" ? "ElementWiseMaximum"
                                                                   : "ElementWiseMinimum";
  EXPECT_EQ(std::count(validated_types.begin(), validated_types.end(), binary_type), 2);
  EXPECT_EQ(std::count(validated_types.begin(), validated_types.end(), "Cast"), 1);
  EXPECT_EQ(validated_types.size(), 3u);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_SimpleOp_AdmissionTest, ::testing::Values("Max", "Min"),
    [](const ::testing::TestParamInfo<const char*>& i) { return std::string(i.param); });

// Legal ONNX single-input variadic ops are currently rejected before backend
// dispatch. This enhancement asserts the provider boundary, not HTP capability.
class QnnUnit_SimpleOp_SingleInputTest : public ::testing::Test,
                                         public ::testing::WithParamInterface<const char*> {};

TEST_P(QnnUnit_SimpleOp_SingleInputTest, RejectedBeforeEmission) {
  OpBuilderTestContext ctx;
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings);
  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{4});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{4});
  auto node = MakeMockNodeUnit(GetParam(), {input}, {output}, "single_input", "", 13);
  const auto* builder = qnn::GetOpBuilder(GetParam());
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, true);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(std::string(status.GetErrorMessage()).find("at least 2 inputs"), std::string::npos);
  EXPECT_EQ(wrapper->GetModelTensorsMap().count("output"), 0u);
  EXPECT_FALSE(wrapper->ComposeQnnGraph());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_SimpleOp_SingleInputTest, ::testing::Values("Sum", "Max", "Min"),
    [](const ::testing::TestParamInfo<const char*>& i) { return std::string(i.param); });

namespace {

// Common alpha construction: stub backend, no HTP validation or session.
void AssertLeakyReluAlpha(const LeakyReluSpec& spec, bool explicit_alpha = true) {
  OpBuilderTestContext ctx;
  auto node = MakeLeakyReluNode(spec, explicit_alpha);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  const auto* builder = qnn::GetOpBuilder("LeakyRelu");
  ASSERT_NE(builder, nullptr);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  const qnn::QnnTensorWrapper* alpha = nullptr;
  for (const auto& entry : wrapper->GetModelTensorsMap()) {
    if (entry.second.GetTensorType() == QNN_TENSOR_TYPE_STATIC) {
      ASSERT_EQ(alpha, nullptr) << "Expected exactly one static alpha tensor";
      alpha = &entry.second;
    }
  }
  ASSERT_NE(alpha, nullptr);
  EXPECT_EQ(alpha->GetTensorDims(), (std::vector<uint32_t>{1}));
  const auto& buffer = qnn::GetQnnTensorClientBuf(alpha->GetQnnTensor());
  ASSERT_NE(buffer.data, nullptr);
  const auto& quant = qnn::GetQnnTensorQParams(alpha->GetQnnTensor());
  const float expected_alpha = explicit_alpha ? spec.alpha : 0.01f;
  if (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    EXPECT_EQ(alpha->GetTensorDataType(), QNN_DATATYPE_UFIXED_POINT_8);
    EXPECT_EQ(quant.quantizationEncoding, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.scaleOffsetEncoding.scale, expected_alpha / 255.0f);
    EXPECT_EQ(quant.scaleOffsetEncoding.offset, 0);
    ASSERT_EQ(buffer.dataSize, 1u);
    EXPECT_EQ(*static_cast<const uint8_t*>(buffer.data), 255u);
  } else if (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    EXPECT_EQ(alpha->GetTensorDataType(), QNN_DATATYPE_FLOAT_16);
    EXPECT_EQ(quant.encodingDefinition, QNN_DEFINITION_UNDEFINED);
    ASSERT_EQ(buffer.dataSize, sizeof(uint16_t));
    uint16_t bits;
    std::memcpy(&bits, buffer.data, sizeof(bits));
    EXPECT_EQ(bits, Ort::Float16_t(expected_alpha).val);
  } else {
    EXPECT_EQ(alpha->GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(quant.encodingDefinition, QNN_DEFINITION_UNDEFINED);
    ASSERT_EQ(buffer.dataSize, sizeof(float));
    float value;
    std::memcpy(&value, buffer.data, sizeof(value));
    EXPECT_FLOAT_EQ(value, expected_alpha);
  }
}

void RunSpaceToDepthFp32Component(const SpaceToDepthSpec& spec) {
  OpBuilderTestContext ctx;
  InstallGraphStubs(ctx);
  ctx.input_info.names = {"input"};
  ctx.input_info.indices["input"] = 0;
  ctx.output_info.names = {"output"};
  ctx.output_info.indices["output"] = 0;
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ASSERT_NO_FATAL_FAILURE(InitializeGraph(ctx, *wrapper));

  auto node = MakeMockNodeUnit("SpaceToDepth",
                               {MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_nhwc)},
                               {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_nhwc)},
                               "SpaceToDepth_node", kMSInternalNHWCDomain, 1, 0,
                               {FakeOpAttr::MakeInt64("blocksize", spec.block_size)});
  const auto* builder = qnn::GetOpBuilder("SpaceToDepth");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertSpaceToDepthGraph(wrapper->GetQnnJSONGraph(), spec, QNN_DATATYPE_FLOAT_32, true);
}

}  // namespace

TEST(QnnUnit_LeakyRelu_ComponentTest, QuantizedAlpha) {
  AssertLeakyReluAlpha(kLeakyReluSpecs[0]);
}

TEST(QnnUnit_LeakyRelu_ComponentTest, FP16Alpha) {
  AssertLeakyReluAlpha(kLeakyReluSpecs[2]);
}

TEST(QnnUnit_LeakyRelu_ComponentTest, DefaultAlpha) {
  auto spec = kLeakyReluSpecs[2];
  spec.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  AssertLeakyReluAlpha(spec, false);
}

TEST(QnnUnit_Xor_ComponentTest, ReusedBooleanInput_PreservesBothEdges) {
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Xor");
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  ctx.input_info.names = {"input"};
  ctx.input_info.indices["input"] = 0;
  ctx.output_info.names = {"Y"};
  ctx.output_info.indices["Y"] = 0;
  static int graph_token;
  int context_token{};
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t, const char*, const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = &graph_token;
    return QNN_GRAPH_NO_ERROR;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t { return QNN_TENSOR_NO_ERROR; };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t { return QNN_GRAPH_NO_ERROR; };
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
  ctx.graph_emitter = ctx.backend_manager.Get()->CreateGraphEmitter();
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, &context_token, "reused_boolean_input", nullptr));
  const std::vector<int64_t> shape{1, 4};
  const auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, shape);
  const auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, shape);
  auto node = MakeMockNodeUnit("Xor", {input, input}, {output}, "Xor_node", "", 17);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(wrapper->GetModelTensorsMap().size(), 2u);
  const auto& cached_input = wrapper->GetQnnTensorWrapper("input");
  EXPECT_EQ(cached_input.GetTensorDataType(), QNN_DATATYPE_BOOL_8);
  EXPECT_EQ(cached_input.GetTensorType(), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_FALSE(cached_input.GetQnnQuantParams().IsQuantized());
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), 1u);
  AssertQnnGraphNode(nodes.begin().value(), QNN_OP_ELEMENT_WISE_XOR, {"input", "input"}, {"Y"});
  AssertQnnGraphTensor(graph.at("tensors").at("input"), shape, static_cast<uint32_t>(QNN_DATATYPE_BOOL_8));
  AssertQnnGraphTensor(graph.at("tensors").at("Y"), shape, static_cast<uint32_t>(QNN_DATATYPE_BOOL_8));
}

TEST(QnnUnit_SpaceToDepth_ComponentTest, Fp32Block2AttributesAndLayout) {
  RunSpaceToDepthFp32Component(kSpaceToDepthFp32Block2);
}

TEST(QnnUnit_SpaceToDepth_ComponentTest, Fp32Block3AttributesAndLayout) {
  RunSpaceToDepthFp32Component(kSpaceToDepthFp32Block3);
}

}  // namespace test
}  // namespace onnxruntime

#endif

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
namespace onnxruntime::test {
namespace {
void AssertSoftplusDefaultTranslation(const nlohmann::json& json) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(nodes.size(), 1u);
  const auto node_it = nodes.cbegin();
  const auto& node = node_it.value();
  AssertQnnGraphNode(node, "ElementWiseNeuron", {"input"}, {"output"});
  AssertQnnGraphTensor(tensors.at("input"), {1, 2, 3}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), {1, 2, 3}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  const auto& params = node.at("scalar_params");
  EXPECT_EQ(params.at("operation"), (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), QNN_OP_ELEMENT_WISE_NEURON_OPERATION_SOFTPLUS}}));
  ASSERT_EQ(params.size(), 3u);
  EXPECT_FLOAT_EQ(params.at("beta").at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), 1.0f);
  EXPECT_FLOAT_EQ(params.at("threshold").at(std::to_string(QNN_DATATYPE_FLOAT_32)).get<float>(), 20.0f);
}
void RunSoftplusDefaultTranslation() {
  g_mock_init_reg.clear();
  OpBuilderTestContext context;
  InstallGraphStubs(context);
  context.input_info.names = {"input"};
  context.input_info.indices = {{"input", 0}};
  context.output_info.names = {"output"};
  context.output_info.indices = {{"output", 0}};
  qnn::ModelSettings settings{};
  auto wrapper = context.CreateWrapper(settings, qnn::QnnBackendType::CPU);
  ASSERT_NO_FATAL_FAILURE(InitializeGraph(context, *wrapper));
  auto node = MakeMockNodeUnit("Softplus", {MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 2, 3})},
                               {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 2, 3})}, "Softplus_node", "", 14);
  const auto* builder = qnn::GetOpBuilder("Softplus");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertSoftplusDefaultTranslation(wrapper->GetQnnJSONGraph());
}
void AssertHardSwishDefaultTranslation(const nlohmann::json& json) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(nodes.size(), 1u);
  const auto node_it = nodes.cbegin();
  const auto& node = node_it.value();
  AssertQnnGraphNode(node, "ElementWiseNeuron", {"input"}, {"output"});
  AssertQnnGraphTensor(tensors.at("input"), {1, 2, 3}, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("output"), {1, 2, 3}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  const auto& params = node.at("scalar_params");
  EXPECT_EQ(params.at("operation"), (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), QNN_OP_ELEMENT_WISE_NEURON_OPERATION_HARD_SWISH}}));
  ASSERT_EQ(params.size(), 1u);
  EXPECT_FALSE(params.contains("alpha"));
  EXPECT_FALSE(params.contains("beta"));
}
void RunHardSwishDefaultTranslation() {
  g_mock_init_reg.clear();
  OpBuilderTestContext context;
  InstallGraphStubs(context);
  context.input_info.names = {"input"};
  context.input_info.indices = {{"input", 0}};
  context.output_info.names = {"output"};
  context.output_info.indices = {{"output", 0}};
  qnn::ModelSettings settings{};
  auto wrapper = context.CreateWrapper(settings, qnn::QnnBackendType::CPU);
  ASSERT_NO_FATAL_FAILURE(InitializeGraph(context, *wrapper));
  auto node = MakeMockNodeUnit("HardSwish", {MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 2, 3})},
                               {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 2, 3})}, "HardSwish_node", "", 14);
  const auto* builder = qnn::GetOpBuilder("HardSwish");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertHardSwishDefaultTranslation(wrapper->GetQnnJSONGraph());
}
}  // namespace
TEST(QnnUnit_SimpleOp_G04Test, SoftplusDefaultTranslation) { RunSoftplusDefaultTranslation(); }
TEST(QnnUnit_SimpleOp_G04Test, HardSwishDefaultTranslation) { RunHardSwishDefaultTranslation(); }
}  // namespace onnxruntime::test
#endif
