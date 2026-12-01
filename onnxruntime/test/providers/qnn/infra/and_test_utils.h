// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/and_specs.h"

namespace onnxruntime {
namespace test {
namespace {

// The initializer registry and its stubs are private to each translation unit.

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

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
