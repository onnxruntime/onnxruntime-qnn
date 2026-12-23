// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"

#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_builder_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_utils.h"

namespace onnxruntime::test {

class QnnUnit_FusedMatMul_OpBuilderTest : public ::testing::TestWithParam<FusedMatMulSpec> {};

TEST_P(QnnUnit_FusedMatMul_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  OpBuilderTestContext ctx;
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
  auto wrapper = MakeSnapshotWrapper(ctx, {kFusedMatMulInputA, kFusedMatMulInputB}, {kFusedMatMulOutput});
  ctx.graph_emitter = ctx.backend_manager.Get()->CreateGraphEmitter();
  ASSERT_NE(ctx.graph_emitter, nullptr);
  const auto context = reinterpret_cast<Qnn_ContextHandle_t>(&ctx.fake_graph_sentinel_);
  ASSERT_TRUE(wrapper->CreateQnnGraph(*ctx.graph_emitter, context, kFusedMatMulNode));

  ASSERT_NO_FATAL_FAILURE(BuildFusedMatMulBuilderModel(*wrapper, ctx, spec));
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulGraph(wrapper->GetQnnJSONGraph(), spec));
  AssertFusedMatMulAlphaConstant(*wrapper, spec);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_FusedMatMul_OpBuilderTest, ::testing::ValuesIn(kFusedMatMulComponentSpecs),
    [](const ::testing::TestParamInfo<FusedMatMulSpec>& info) { return info.param.name; });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
