// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

// The standard binary QDQ model with two runtime inputs, graph I/O quantization
// in QNN, and the same quantized dtype on both inputs and the output.
inline void AssertBinaryQDQGraph(const nlohmann::json& graph, const std::string& op_type,
                                 const std::vector<int64_t>& lhs_shape, const std::vector<int64_t>& rhs_shape,
                                 const std::vector<int64_t>& output_shape, uint32_t quantized_dtype) {
  const auto& qnn_graph = graph.at("graph");
  const auto& tensors = qnn_graph.at("tensors");

  EXPECT_EQ(qnn_graph.at("nodes").size(), 4u);
  AssertQnnGraphNodeByOutput(graph, op_type, {"qdq_in0_q_out", "qdq_in1_q_out"}, {"qdq_out_q_out"});
  AssertQnnGraphNodeByOutput(graph, QNN_OP_QUANTIZE, {"quant_input_defs_0"}, {"qdq_in0_q_out"});
  AssertQnnGraphNodeByOutput(graph, QNN_OP_QUANTIZE, {"quant_input_defs_1"}, {"qdq_in1_q_out"});
  AssertQnnGraphNodeByOutput(graph, QNN_OP_DEQUANTIZE, {"qdq_out_q_out"}, {"qdq_out_dq_out"});

  AssertQnnGraphTensor(tensors.at("qdq_in0_q_out"), lhs_shape, quantized_dtype);
  AssertQnnGraphTensor(tensors.at("qdq_in1_q_out"), rhs_shape, quantized_dtype);
  AssertQnnGraphTensor(tensors.at("qdq_out_dq_out"), output_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("qdq_out_q_out"), output_shape, quantized_dtype);
  AssertQnnGraphTensor(tensors.at("quant_input_defs_0"), lhs_shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("quant_input_defs_1"), rhs_shape, QNN_DATATYPE_FLOAT_32);
}

}  // namespace onnxruntime::test
