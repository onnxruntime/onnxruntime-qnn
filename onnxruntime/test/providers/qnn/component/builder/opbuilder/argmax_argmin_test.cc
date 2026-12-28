// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "QnnOpDef.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {
namespace {

struct ArgMaxArgMinGraphSpec {
  uint32_t axis;
  bool keep_dims;
  bool graph_output;
};

void AssertArgMaxArgMinGraph(const nlohmann::json& json, const std::string& op_type,
                             const std::vector<int64_t>& input_shape,
                             const std::vector<int64_t>& output_shape,
                             const ArgMaxArgMinGraphSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  ASSERT_EQ(nodes.size(), spec.graph_output ? 2u : 1u);
  const char* reduction_type = op_type == "ArgMax" ? QNN_OP_ARGMAX : QNN_OP_ARGMIN;
  const nlohmann::json* reduction = nullptr;
  const nlohmann::json* cast = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") == reduction_type) {
      ASSERT_EQ(reduction, nullptr);
      reduction = &node;
    } else {
      EXPECT_EQ(node.at("type"), QNN_OP_CAST);
      ASSERT_EQ(cast, nullptr);
      cast = &node;
    }
  }
  ASSERT_NE(reduction, nullptr);
  ASSERT_EQ(reduction->at("output_names").size(), 1u);
  const auto reduction_output = reduction->at("output_names")[0].get<std::string>();
  AssertQnnGraphNode(*reduction, reduction_type, {"input"}, {reduction_output});
  const auto& params = reduction->at("scalar_params");
  ASSERT_EQ(params.size(), 2u);
  EXPECT_EQ(params.at(QNN_OP_ARGMAX_PARAM_AXIS),
            (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), spec.axis}}));
  EXPECT_EQ(params.at(QNN_OP_ARGMAX_PARAM_KEEP_DIMS),
            (nlohmann::json{{std::to_string(QNN_DATATYPE_BOOL_8), spec.keep_dims ? 1 : 0}}));

  const auto& tensors = graph.at("tensors");
  AssertQnnGraphTensor(tensors.at("input"), input_shape, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("input").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  AssertQnnGraphTensor(tensors.at(reduction_output), output_shape, QNN_DATATYPE_INT_32);
  if (spec.graph_output) {
    ASSERT_NE(cast, nullptr);
    EXPECT_NE(reduction_output, "output");
    EXPECT_EQ(tensors.at(reduction_output).at("type"), QNN_TENSOR_TYPE_NATIVE);
    AssertQnnGraphNode(*cast, QNN_OP_CAST, {reduction_output}, {"output"});
    AssertQnnGraphTensor(tensors.at("output"), output_shape, QNN_DATATYPE_INT_64);
    EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_APP_READ);
  } else {
    EXPECT_EQ(cast, nullptr);
    EXPECT_EQ(reduction_output, "output");
    EXPECT_EQ(tensors.at("output").at("type"), QNN_TENSOR_TYPE_NATIVE);
  }
}

// Common translation contract with a stub backend; no ORT session or device.
void AssertArgMaxArgMinTranslation(const std::string& op_type, const std::vector<int64_t>& input_shape,
                                   const std::vector<int64_t>& output_shape, std::vector<FakeOpAttr> attrs,
                                   std::optional<ArgMaxArgMinGraphSpec> expected_graph = std::nullopt) {
  const qnn::IOpBuilder* builder = qnn::GetOpBuilder(op_type);
  ASSERT_NE(builder, nullptr);

  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"input"};
  ctx.input_info.indices = {{"input", 0}};
  if (expected_graph && expected_graph->graph_output) {
    ctx.output_info.names.push_back("output");
    ctx.output_info.indices["output"] = 0;
  }
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);

  int context_token{};
  if (expected_graph) {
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
    ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
    ASSERT_NE(ctx.graph_emitter, nullptr);
    ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, reinterpret_cast<Qnn_ContextHandle_t>(&context_token), "argm"));
  }

  auto input = MakeMockIODef("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input_shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, output_shape);
  auto node_unit = MakeMockNodeUnit(op_type, {input}, {output}, "argm_node", "", 13, 0, std::move(attrs));
  const auto status = builder->AddToModelBuilder(*wrapper, node_unit, ctx.ort_logger, /*do_op_validation=*/false);
  if (!expected_graph) {
    EXPECT_FALSE(status.IsOK());
    return;
  }
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertArgMaxArgMinGraph(wrapper->GetQnnJSONGraph(), op_type, input_shape, output_shape, *expected_graph);
}

}  // namespace

TEST(QnnUnit_ArgMaxMin_ComponentTest, DefaultsAndGraphOutputInt64ConversionSucceed) {
  for (const char* op_type : {"ArgMax", "ArgMin"}) {
    SCOPED_TRACE(op_type);
    AssertArgMaxArgMinTranslation(op_type, {1, 3, 4, 4}, {1, 3, 4, 4}, {},
                                  ArgMaxArgMinGraphSpec{/*axis=*/0, /*keep_dims=*/true, /*graph_output=*/true});
  }
}

TEST(QnnUnit_ArgMaxMin_ComponentTest, NegativeAxisAndKeepDimsFalseSucceed) {
  for (const char* op_type : {"ArgMax", "ArgMin"}) {
    SCOPED_TRACE(op_type);
    AssertArgMaxArgMinTranslation(op_type, {1, 3, 4, 4}, {1, 3, 4},
                                  {FakeOpAttr::MakeInt64("axis", -1), FakeOpAttr::MakeInt64("keepdims", 0)},
                                  ArgMaxArgMinGraphSpec{/*axis=*/3, /*keep_dims=*/false, /*graph_output=*/false});
  }
}

TEST(QnnUnit_ArgMaxMin_ComponentTest, SelectLastIndexNonZeroIsRejected) {
  for (const char* op_type : {"ArgMax", "ArgMin"}) {
    SCOPED_TRACE(op_type);
    AssertArgMaxArgMinTranslation(op_type, {1, 3, 4, 4}, {1, 3, 4, 1},
                                  {FakeOpAttr::MakeInt64("select_last_index", 1)});
  }
}

TEST(QnnUnit_ArgMaxMin_ComponentTest, AxisOutsideInputRankIsRejected) {
  for (const char* op_type : {"ArgMax", "ArgMin"}) {
    SCOPED_TRACE(op_type);
    AssertArgMaxArgMinTranslation(op_type, {1, 3, 4}, {1, 3, 1},
                                  {FakeOpAttr::MakeInt64("axis", 3)});
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
