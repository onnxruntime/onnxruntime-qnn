// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/scatterelements/scatterelements_utils.h"

namespace onnxruntime::test {

TEST(QnnUnit_ScatterElements_ComponentTest, FloatDynamicAddBreadth) {
  const auto& spec = kScatterElementsSpecs[6];
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  ctx.input_info.names = {"input_defs_1_0", "input_defs_2_0", "input_defs_3_0"};
  ctx.input_info.indices = {{"input_defs_1_0", 0}, {"input_defs_2_0", 1}, {"input_defs_3_0", 2}};
  ctx.output_info.names = {"Y"};
  ctx.output_info.indices = {{"Y", 0}};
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
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  ctx.graph_emitter = ctx.backend_manager.GetMutable()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  const auto context = reinterpret_cast<Qnn_ContextHandle_t>(&ctx.fake_graph_sentinel_);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, context, "scatter_elements_component"));
  auto node = MakeScatterElementsNode(spec);
  const auto* builder = qnn::GetOpBuilder("ScatterElements");
  ASSERT_NE(builder, nullptr);
  auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  AssertScatterElementsGraph(wrapper->GetQnnJSONGraph(), spec);
}

}  // namespace onnxruntime::test

#endif
