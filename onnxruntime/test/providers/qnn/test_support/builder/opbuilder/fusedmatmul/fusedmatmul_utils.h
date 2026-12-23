// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_specs.h"

namespace onnxruntime::test {

inline void AssertFusedMatMulFloatTensor(const nlohmann::json& tensor,
                                         const std::vector<int64_t>& shape, Qnn_DataType_t dtype,
                                         Qnn_TensorType_t kind) {
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  EXPECT_EQ(tensor.at("data_type"), dtype);
  EXPECT_EQ(tensor.at("type"), kind);
  EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
}

// Assert against edges and types rather than generated node or tensor IDs.
inline void AssertFusedMatMulGraph(
    const nlohmann::json& json, const FusedMatMulSpec& spec,
    const std::array<std::string, 2>& input_names = {kFusedMatMulInputA, kFusedMatMulInputB},
    const std::string& output_name = kFusedMatMulOutput) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const bool qdq = spec.data == FusedMatMulData::QDQU8 || spec.data == FusedMatMulData::QDQU16;
  const auto dtype = spec.data == FusedMatMulData::Fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
  const bool has_alpha = spec.alpha != 1.0f;
  const nlohmann::json* matmul = nullptr;
  const nlohmann::json* multiply = nullptr;
  size_t transpose_count = 0;
  for (const auto& node : nodes) {
    EXPECT_EQ(node.at("package"), QNN_OP_PACKAGE_NAME_QTI_AISW);
    const auto& type = node.at("type");
    if (type == QNN_OP_MAT_MUL) {
      ASSERT_EQ(matmul, nullptr);
      matmul = &node;
    } else if (type == QNN_OP_ELEMENT_WISE_MULTIPLY) {
      ASSERT_EQ(multiply, nullptr);
      multiply = &node;
    } else if (type == QNN_OP_TRANSPOSE) {
      ++transpose_count;
    } else {
      EXPECT_TRUE(qdq && (type == QNN_OP_QUANTIZE || type == QNN_OP_DEQUANTIZE)) << type;
    }
  }
  ASSERT_NE(matmul, nullptr);
  ASSERT_EQ(multiply != nullptr, has_alpha);
  ASSERT_EQ(transpose_count, static_cast<size_t>(!spec.batch_perm_a.empty()) + !spec.batch_perm_b.empty());
  EXPECT_EQ(nodes.size(), 1u + has_alpha + transpose_count + (qdq ? 6u : 0u));
  const auto& matmul_inputs = matmul->at("input_names");
  ASSERT_EQ(matmul_inputs.size(), 2u);
  const auto& scalar_params = matmul->at("scalar_params");
  const std::string bool_type = std::to_string(QNN_DATATYPE_BOOL_8);
  const std::array<const char*, 2> param_names{QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0, QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1};
  const std::array<bool, 2> matrix_transpose{spec.trans_a, spec.trans_b};
  const std::array<const std::vector<uint32_t>*, 2> batch_perms{&spec.batch_perm_a, &spec.batch_perm_b};
  const std::array<const std::vector<int64_t>*, 2> input_shapes{&spec.a_shape, &spec.b_shape};
  for (size_t i = 0; i < input_names.size(); ++i) {
    const auto& name = input_names[i];
    const auto& shape = *input_shapes[i];
    const auto& perm = *batch_perms[i];
    const auto* param = param_names[i];
    const auto matmul_input = matmul_inputs.at(i).get<std::string>();
    ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulFloatTensor(tensors.at(name), shape, dtype,
                                                         qdq ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_WRITE));
    if (matrix_transpose[i] && !perm.empty()) {
      EXPECT_FALSE(scalar_params.contains(param));
    } else {
      ASSERT_TRUE(scalar_params.contains(param)) << param;
      EXPECT_EQ(scalar_params.at(param).at(bool_type), static_cast<int>(matrix_transpose[i])) << param;
    }
    if (perm.empty()) {
      EXPECT_EQ(matmul_input, name);
      continue;
    }
    const nlohmann::json* transpose = nullptr;
    for (const auto& node : nodes) {
      if (node.at("type") == QNN_OP_TRANSPOSE && node.at("output_names") == nlohmann::json::array({matmul_input})) {
        ASSERT_EQ(transpose, nullptr);
        transpose = &node;
      }
    }
    ASSERT_NE(transpose, nullptr);
    EXPECT_EQ(transpose->at("input_names"), nlohmann::json::array({name}));
    const auto& params = transpose->at("tensor_params").at(QNN_OP_TRANSPOSE_PARAM_PERM);
    ASSERT_EQ(params.size(), 1u);
    const auto& perm_tensor = *params.begin();
    EXPECT_EQ(perm_tensor.at("data"), nlohmann::json(perm));
    EXPECT_EQ(perm_tensor.at("dims"), nlohmann::json::array({perm.size()}));
    EXPECT_EQ(perm_tensor.at("data_type"), QNN_DATATYPE_UINT_32);
    std::vector<int64_t> transposed_shape;
    for (const auto axis : perm) {
      transposed_shape.push_back(shape.at(axis));
    }
    ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulFloatTensor(tensors.at(matmul_input), transposed_shape, dtype,
                                                         QNN_TENSOR_TYPE_NATIVE));
  }

  const auto& matmul_outputs = matmul->at("output_names");
  ASSERT_EQ(matmul_outputs.size(), 1u);
  if (has_alpha) {
    const auto& inputs = multiply->at("input_names");
    ASSERT_EQ(inputs.size(), 2u);
    EXPECT_EQ(inputs.at(0), matmul_outputs.at(0));
    ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulFloatTensor(tensors.at(inputs.at(0).get<std::string>()),
                                                         spec.output_shape, dtype, QNN_TENSOR_TYPE_NATIVE));
    ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulFloatTensor(tensors.at(inputs.at(1).get<std::string>()),
                                                         {1}, dtype, QNN_TENSOR_TYPE_STATIC));
    EXPECT_EQ(multiply->at("output_names"), nlohmann::json::array({output_name}));
  } else {
    EXPECT_EQ(matmul_outputs, nlohmann::json::array({output_name}));
  }
  ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulFloatTensor(tensors.at(output_name), spec.output_shape, dtype,
                                                       qdq ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ));
}

}  // namespace onnxruntime::test
