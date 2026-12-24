// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "QnnOpDef.h"
#include "test/providers/qnn/test_support/builder/opbuilder/argmax_argmin/argmax_argmin_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

namespace onnxruntime::test {

inline void AssertArgMaxArgMinGraph(const nlohmann::json& json, const ArgMaxMinSpec& spec) {
  const auto& graph = json.at("graph");
  const std::string type = std::string(spec.op_type) == "ArgMax" ? QNN_OP_ARGMAX : QNN_OP_ARGMIN;
  const nlohmann::json* reduction = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == type) {
      ASSERT_EQ(reduction, nullptr);
      reduction = &node;
    }
  }
  ASSERT_NE(reduction, nullptr);
  ASSERT_EQ(reduction->at("input_names").size(), 1u);
  ASSERT_EQ(reduction->at("output_names").size(), 1u);
  const auto input_name = reduction->at("input_names")[0].get<std::string>();
  const auto index_name = reduction->at("output_names")[0].get<std::string>();
  const auto axis = spec.axis.value_or(0);
  const auto canonical_axis = axis < 0 ? axis + static_cast<int64_t>(spec.input_shape.size()) : axis;
  const auto& params = reduction->at("scalar_params");
  EXPECT_EQ(params.at(QNN_OP_ARGMAX_PARAM_AXIS).at(std::to_string(QNN_DATATYPE_UINT_32)), canonical_axis);
  EXPECT_EQ(params.at(QNN_OP_ARGMAX_PARAM_KEEP_DIMS).at(std::to_string(QNN_DATATYPE_BOOL_8)), spec.keepdims.value_or(1) != 0 ? 1 : 0);
  const auto& input = graph.at("tensors").at(input_name);
  AssertQnnGraphTensor(input, spec.input_shape, QNN_DATATYPE_UFIXED_POINT_8);
  const auto qparams = ComputeTestQparams(kArgMaxMinInputMin, kArgMaxMinInputMax, QnnTestQuantType::UInt8);
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(input, qparams.scale, -static_cast<int32_t>(qparams.zero_point)));
  const auto& indices = graph.at("tensors").at(index_name);
  AssertQnnGraphTensor(indices, spec.output_shape, QNN_DATATYPE_INT_32);
  EXPECT_EQ(indices.at("type"), QNN_TENSOR_TYPE_NATIVE);
  EXPECT_EQ(indices.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  const nlohmann::json* cast = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == QNN_OP_CAST && node.at("input_names") == nlohmann::json(std::vector<std::string>{index_name})) {
      ASSERT_EQ(cast, nullptr);
      cast = &node;
    }
  }
  ASSERT_NE(cast, nullptr);
  ASSERT_EQ(cast->at("output_names").size(), 1u);
  const auto output_name = cast->at("output_names")[0].get<std::string>();
  AssertQnnGraphTensor(graph.at("tensors").at(output_name), spec.output_shape, QNN_DATATYPE_INT_64);
  EXPECT_EQ(graph.at("tensors").at(output_name).at("type"), QNN_TENSOR_TYPE_APP_READ);
  EXPECT_EQ(graph.at("tensors").at(output_name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  const uint32_t input_dtype = input.at("type") == QNN_TENSOR_TYPE_APP_WRITE
                                   ? QNN_DATATYPE_UFIXED_POINT_8
                                   : QNN_DATATYPE_FLOAT_32;
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_name, true, spec.input_shape, input_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, output_name, false, spec.output_shape, QNN_DATATYPE_INT_64));
}

}  // namespace onnxruntime::test
