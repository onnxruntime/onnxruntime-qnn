// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <regex>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_graph_emitter.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/logical_compare_specs.h"

namespace onnxruntime::test {
namespace {

struct LogicalCompareRecording {
  const LogicalCompareSpec& spec;
  uint32_t tensors = 0;
  uint32_t nodes = 0;
};

void CheckTensor(const Qnn_Tensor_t& tensor, const char* name,
                 Qnn_DataType_t dtype, const std::vector<int64_t>& shape) {
  EXPECT_STREQ(qnn::GetQnnTensorName(tensor), name);
  EXPECT_EQ(qnn::GetQnnTensorDataType(tensor), dtype);
  ASSERT_EQ(qnn::GetQnnTensorRank(tensor), shape.size());
  const auto* dims = qnn::GetQnnTensorDims(tensor);
  for (size_t i = 0; i < shape.size(); ++i) EXPECT_EQ(dims[i], shape[i]);
}

void RunLogicalCompareComponent(const LogicalCompareSpec& spec) {
  const auto* builder = qnn::GetOpBuilder(spec.op_type);
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  LogicalCompareRecording recording{spec};
  ctx.qnn_interface.graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                     const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = context;
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.tensorCreateGraphTensor = [](Qnn_GraphHandle_t graph, Qnn_Tensor_t* tensor) -> Qnn_ErrorHandle_t {
    auto& capture = *static_cast<LogicalCompareRecording*>(graph);
    qnn::SetQnnTensorID(*tensor, ++capture.tensors);
    return QNN_SUCCESS;
  };
  ctx.qnn_interface.graphAddNode = [](Qnn_GraphHandle_t graph, Qnn_OpConfig_t op) -> Qnn_ErrorHandle_t {
    auto& capture = *static_cast<LogicalCompareRecording*>(graph);
    ++capture.nodes;
    EXPECT_EQ(op.version, QNN_OPCONFIG_VERSION_1);
    // The production name generator adds a counter when a base name is reused.
    EXPECT_TRUE(std::regex_match(op.v1.name, std::regex{"logical_op(_[0-9]+)?"}));
    EXPECT_STREQ(op.v1.packageName, "qti.aisw");
    EXPECT_STREQ(op.v1.typeName, capture.spec.qnn_op_type);
    EXPECT_EQ(op.v1.numOfParams, 0u);
    EXPECT_EQ(op.v1.numOfInputs, 2u);
    EXPECT_EQ(op.v1.numOfOutputs, 1u);
    if (op.v1.numOfInputs == 2 && op.v1.numOfOutputs == 1) {
      CheckTensor(op.v1.inputTensors[0], "input0", QNN_DATATYPE_FLOAT_32, capture.spec.shape);
      CheckTensor(op.v1.inputTensors[1], "input1", QNN_DATATYPE_FLOAT_32, capture.spec.shape);
      CheckTensor(op.v1.outputTensors[0], "output", QNN_DATATYPE_BOOL_8, capture.spec.shape);
    }
    return QNN_SUCCESS;
  };

  // Common FP32 translation from the legacy CPU cases. No backend validation
  // or numerical CPU behavior is asserted by this recording boundary.
  auto wrapper = ctx.CreateWrapper(qnn::ModelSettings{});
  qnn::QnnGraphEmitter emitter{ctx.qnn_interface};
  ASSERT_TRUE(wrapper->CreateQnnGraph(emitter, &recording, "logical_comp_graph", nullptr));
  auto input0 = MakeMockIODef("input0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape);
  auto input1 = MakeMockIODef("input1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape);
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.shape);
  auto unit = MakeMockNodeUnit(spec.op_type, {input0, input1}, {output}, "logical_op", "", spec.opset);
  auto status = builder->AddToModelBuilder(*wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph());
  EXPECT_EQ(recording.nodes, 1u);
  EXPECT_EQ(recording.tensors, 3u);
}

}  // namespace

class QnnUnit_LogicalCompare_ComponentTest : public ::testing::TestWithParam<LogicalCompareSpec> {};

TEST_P(QnnUnit_LogicalCompare_ComponentTest, Case) {
  RunLogicalCompareComponent(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_LogicalCompare_ComponentTest, ::testing::ValuesIn(kLogicalCompareSpecs),
    [](const ::testing::TestParamInfo<LogicalCompareSpec>& i) { return std::string(i.param.name); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
