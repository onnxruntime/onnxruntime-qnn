// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/quantizelinear_utils.h"

namespace onnxruntime::test {
namespace {

// This flow owns the real HTP wrapper and sequential mock/global-API lifetimes.
// Accuracy executes the shared serialized model through an ORT session instead.
void RunQuantizeLinearU8TransposeSnapshot() {
  const auto& spec = kQuantizeLinearTransposeU8Spec;
  ModelTestBuilder model;
  BuildQuantizeLinearTransposeU8Model()(model);
  const auto& graph = model.model_.graph();
  ASSERT_EQ(graph.node_size(), 3);
  ASSERT_EQ(graph.initializer_size(), 4);
  RegisterQuantizeLinearInitializers(graph);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input0"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  EXPECT_FALSE(wrapper->GetModelSettings().offload_graph_io_quantization);
  for (int index = 0; index < graph.node_size(); ++index) {
    const auto& node = graph.node(index);
    const auto* builder = qnn::GetOpBuilder(node.op_type());
    ASSERT_NE(builder, nullptr);
    if (node.op_type() == "Transpose") {
      // Raw ModelProto has no inferred intermediate types/shapes. Attach the
      // concrete shared spec; production Transpose inherits the prior Q tensor.
      ASSERT_EQ(node.input_size(), 1);
      ASSERT_EQ(node.output_size(), 1);
      auto unit = MakeMockNodeUnit(node.op_type(),
                                   {MakeMockIODef(node.input(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.input_shape)},
                                   {MakeMockIODef(node.output(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, spec.output_shape)},
                                   node.name(), node.domain(), spec.opset, static_cast<size_t>(index));
      EXPECT_FALSE(unit.Get().Inputs()[0].quant_param.has_value());
      const auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
      ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    } else {
      auto unit = BuildQuantizeLinearU8Node(node, static_cast<size_t>(index));
      ASSERT_EQ(unit.Get().UnitType(), OrtNodeUnit::Type::SingleNode);
      ASSERT_EQ(unit.Get().Inputs().size(), 1u);
      ASSERT_EQ(unit.Get().Outputs().size(), 1u);
      const auto& quantized = node.op_type() == "QuantizeLinear" ? unit.Get().Outputs()[0] : unit.Get().Inputs()[0];
      ASSERT_TRUE(quantized.quant_param.has_value());
      EXPECT_EQ(quantized.type, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      const auto status = builder->AddToModelBuilder(*wrapper, unit.Get(), ctx.ort_logger, false);
      ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    }
  }
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertQuantizeLinearTransposeU8Graph(wrapper->GetQnnJSONGraph()));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}

}  // namespace

TEST(QnnSnapshot_SimpleOp_OpBuilder_QuantizeLinearTest, QuantizeLinearU8TransposeDefaultPerm) {
  RunQuantizeLinearU8TransposeSnapshot();
}

}  // namespace onnxruntime::test
#endif
