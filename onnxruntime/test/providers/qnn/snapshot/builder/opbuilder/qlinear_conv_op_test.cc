// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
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

void AssertQLinearConvStaticPayload(qnn::QnnModelWrapper& wrapper,
                                    const ONNX_NAMESPACE::ModelProto& model, const QLinearConvSpec& spec) {
  const nlohmann::json* conv = nullptr;
  const auto& graph = wrapper.GetQnnJSONGraph();
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type") == QNN_OP_CONV_2D || node.at("type") == QNN_OP_CONV_3D ||
        node.at("type") == QNN_OP_DEPTH_WISE_CONV_2D) {
      ASSERT_EQ(conv, nullptr);
      conv = &node;
    }
  }
  ASSERT_NE(conv, nullptr);
  const ONNX_NAMESPACE::TensorProto* weight = nullptr;
  const ONNX_NAMESPACE::TensorProto* bias = nullptr;
  for (const auto& initializer : model.graph().initializer()) {
    if (initializer.name() == "w") weight = &initializer;
    if (initializer.name() == "B") bias = &initializer;
  }
  ASSERT_NE(weight, nullptr);
  const size_t channels = static_cast<size_t>(spec.w_shape[1]);
  const size_t outputs = static_cast<size_t>(spec.w_shape[0]);
  const size_t spatial = weight->raw_data().size() / (channels * outputs);
  std::vector<uint8_t> expected(weight->raw_data().size());
  // Independent OI<spatial> -> <spatial>IO indexing. Do not invoke the
  // production transpose helper as the oracle for its own output bytes.
  for (size_t o = 0; o < outputs; ++o) {
    for (size_t c = 0; c < channels; ++c) {
      for (size_t s = 0; s < spatial; ++s) {
        expected[(s * channels + c) * outputs + o] =
            static_cast<uint8_t>(weight->raw_data()[(o * channels + c) * spatial + s]);
      }
    }
  }
  const auto name = conv->at("input_names").at(1).get<std::string>();
  const auto& tensors = wrapper.GetModelTensorsMap();
  ASSERT_NE(tensors.find(name), tensors.end());
  const auto& weight_tensor = tensors.at(name).GetQnnTensor();
  EXPECT_EQ(qnn::GetQnnTensorType(weight_tensor), QNN_TENSOR_TYPE_STATIC);
  const auto& buffer = qnn::GetQnnTensorClientBuf(weight_tensor);
  ASSERT_EQ(buffer.dataSize, expected.size());
  ASSERT_NE(buffer.data, nullptr);
  EXPECT_EQ(std::memcmp(buffer.data, expected.data(), expected.size()), 0);
  if (spec.has_bias) {
    ASSERT_NE(bias, nullptr);
    EXPECT_EQ(conv->at("input_names").at(2), "B");
    ASSERT_NE(tensors.find("B"), tensors.end());
    const auto& bias_tensor = tensors.at("B").GetQnnTensor();
    EXPECT_EQ(qnn::GetQnnTensorType(bias_tensor), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(qnn::GetQnnTensorDataType(bias_tensor), QNN_DATATYPE_SFIXED_POINT_32);
    // Both original bias variants deliberately have this same int32 payload.
    constexpr std::array<int32_t, 4> canonical_bias{-5419, -1806, 1806, 5419};
    ASSERT_EQ(bias->raw_data().size(), sizeof(canonical_bias));
    EXPECT_EQ(std::memcmp(bias->raw_data().data(), canonical_bias.data(), sizeof(canonical_bias)), 0);
    const auto& bias_buffer = qnn::GetQnnTensorClientBuf(bias_tensor);
    ASSERT_EQ(bias_buffer.dataSize, sizeof(canonical_bias));
    ASSERT_NE(bias_buffer.data, nullptr);
    EXPECT_EQ(std::memcmp(bias_buffer.data, canonical_bias.data(), sizeof(canonical_bias)), 0);
  } else {
    EXPECT_EQ(bias, nullptr);
    EXPECT_EQ(conv->at("input_names").size(), 2u);
  }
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
