// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <stdexcept>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/qlinear_conv/qlinearconv_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void InstallQLinearConvInitializerStubs(const ONNX_NAMESPACE::ModelProto& model, OpBuilderTestContext& context) {
  g_mock_init_reg.clear();
  for (const auto& initializer : model.graph().initializer()) {
    MockInitSpec value;
    value.elem_type = static_cast<ONNXTensorElementDataType>(initializer.data_type());
    value.dims.assign(initializer.dims().begin(), initializer.dims().end());
    value.raw_bytes.assign(initializer.raw_data().begin(), initializer.raw_data().end());
    g_mock_init_reg.Add(initializer.name(), std::move(value));
  }
  // Install after the actual shared model has populated the maintained registry.
  SetupMockInitRegistryStubs(context);
}

MockNodeUnit MakeQLinearConvSnapshotNode(const ONNX_NAMESPACE::ModelProto& model,
                                         const ONNX_NAMESPACE::NodeProto& node, const QLinearConvSpec& spec) {
  const auto activation_type = spec.dtypes == QLinearConvDTypes::S8
                                   ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
                                   : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  auto make_io = [&](const std::string& name) {
    for (const auto& initializer : model.graph().initializer()) {
      if (initializer.name() == name) {
        return MakeMockIODef(name, static_cast<ONNXTensorElementDataType>(initializer.data_type()),
                             std::vector<int64_t>(initializer.dims().begin(), initializer.dims().end()));
      }
    }
    if (name == "x") return MakeMockIODef(name, activation_type, spec.x_shape);
    if (name == "y_q") return MakeMockIODef(name, activation_type, spec.output_shape);
    if (name == "y") return MakeMockIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shape);
    throw std::runtime_error("Unexpected QLinearConv model tensor " + name);
  };
  std::vector<OrtNodeUnitIODef> inputs, outputs;
  for (const auto& name : node.input()) inputs.push_back(make_io(name));
  for (const auto& name : node.output()) outputs.push_back(make_io(name));
  std::vector<FakeOpAttr> attributes;
  for (const auto& attribute : node.attribute()) {
    if (attribute.type() == ONNX_NAMESPACE::AttributeProto_AttributeType_STRING) {
      attributes.push_back(FakeOpAttr::MakeString(attribute.name(), attribute.s()));
    } else if (attribute.type() == ONNX_NAMESPACE::AttributeProto_AttributeType_INT) {
      attributes.push_back(FakeOpAttr::MakeInt64(attribute.name(), attribute.i()));
    } else if (attribute.type() == ONNX_NAMESPACE::AttributeProto_AttributeType_INTS) {
      attributes.push_back(FakeOpAttr::MakeInt64s(attribute.name(),
                                                  std::vector<int64_t>(attribute.ints().begin(), attribute.ints().end())));
    } else {
      throw std::runtime_error("Unexpected QLinearConv model attribute " + attribute.name());
    }
  }
  return MakeMockNodeUnit(node.op_type(), std::move(inputs), std::move(outputs), node.name(), node.domain(),
                          spec.opset, node.op_type() == "QLinearConv" ? 0 : 1, std::move(attributes));
}

void RunQLinearConvSnapshot(const QLinearConvSpec& spec) {
  // Real model construction/Ort::Value use precedes any mock global-API holder.
  ModelTestBuilder model;
  BuildQLinearConvModel(spec)(model);
  ASSERT_EQ(model.graph_->node_size(), 2);
  OpBuilderTestContext context;
  InstallQLinearConvInitializerStubs(model.model_, context);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"x"}, {"y"});
  ASSERT_NE(wrapper, nullptr);
  // Only one mock holder may override Ort::GetApi at a time. The shared model
  // gives DQ its original inputs; its quantized y_q wrapper is already emitted.
  for (const auto& source_node : model.graph_->node()) {
    auto node = MakeQLinearConvSnapshotNode(model.model_, source_node, spec);
    const auto* builder = qnn::GetOpBuilder(source_node.op_type());
    ASSERT_NE(builder, nullptr);
    const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvGraph(wrapper->GetQnnJSONGraph(), spec));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvStaticPayload(*wrapper, model.model_, spec));
  AssertSnapshotJson(*wrapper, spec.name);
}

}  // namespace

class QnnSnapshot_QLinearConv_OpBuilderTest : public ::testing::TestWithParam<QLinearConvSpec> {};

TEST_P(QnnSnapshot_QLinearConv_OpBuilderTest, Case) {
  RunQLinearConvSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_QLinearConv_OpBuilderTest, ::testing::ValuesIn(kQLinearConvSpecs),
    [](const ::testing::TestParamInfo<QLinearConvSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !ORT_MINIMAL_BUILD && QNN_EP_INTERNAL_SYMBOL_ACCESS
