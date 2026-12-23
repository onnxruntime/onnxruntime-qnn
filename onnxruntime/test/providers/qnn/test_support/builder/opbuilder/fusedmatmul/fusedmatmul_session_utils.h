// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_utils.h"

namespace onnxruntime::test {

inline std::array<TestInputDef<float>, 2> MakeFusedMatMulInputs(const FusedMatMulSpec& spec) {
  const auto input = [](const std::vector<int64_t>& shape) {
    const auto size = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>{});
    return TestInputDef<float>(shape, false, GetFloatDataInRange(-1.0f, 1.0f, size));
  };
  return {input(spec.a_shape), input(spec.b_shape)};
}

inline void BuildFusedMatMulNode(ModelTestBuilder& builder, const FusedMatMulSpec& spec,
                                 const std::string& input_a, const std::string& input_b, const char* output) {
  builder.AddNode(kFusedMatMulNode, "FusedMatMul", {input_a, input_b}, {output}, kMSDomain,
                  {builder.MakeScalarAttribute("transA", static_cast<int64_t>(spec.trans_a)),
                   builder.MakeScalarAttribute("transB", static_cast<int64_t>(spec.trans_b)),
                   builder.MakeScalarAttribute("transBatchA", static_cast<int64_t>(!spec.batch_perm_a.empty())),
                   builder.MakeScalarAttribute("transBatchB", static_cast<int64_t>(!spec.batch_perm_b.empty())),
                   builder.MakeScalarAttribute("alpha", spec.alpha)});
}

inline GetTestModelFn BuildFusedMatMulFloatModel(const FusedMatMulSpec& spec,
                                                 const std::array<TestInputDef<float>, 2>& inputs) {
  return [spec, inputs](ModelTestBuilder& builder) {
    if (spec.data == FusedMatMulData::Fp16) {
      MakeTestInput<Ort::Float16_t>(builder, kFusedMatMulInputA, ConvertToFP16InputDef(inputs[0]));
      MakeTestInput<Ort::Float16_t>(builder, kFusedMatMulInputB, ConvertToFP16InputDef(inputs[1]));
    } else {
      MakeTestInput<float>(builder, kFusedMatMulInputA, inputs[0]);
      MakeTestInput<float>(builder, kFusedMatMulInputB, inputs[1]);
    }
    builder.MakeOutput(kFusedMatMulOutput);
    BuildFusedMatMulNode(builder, spec, kFusedMatMulInputA, kFusedMatMulInputB, kFusedMatMulOutput);
  };
}

template <typename QType>
GetTestQDQModelFn<QType> BuildFusedMatMulQDQModel(const FusedMatMulSpec& spec,
                                                  const std::array<TestInputDef<float>, 2>& inputs) {
  return [spec, inputs](ModelTestBuilder& builder, std::vector<QuantParams<QType> >& output_qparams) {
    constexpr bool use_contrib_qdq = std::is_same_v<QType, uint16_t>;
    MakeTestInput<float>(builder, kFusedMatMulInputA, inputs[0]);
    const auto params_a = GetTestInputQuantParams<QType>(inputs[0]);
    const auto a = AddQDQNodePair<QType>(builder, "qdq_input_a", kFusedMatMulInputA,
                                         params_a.scale, params_a.zero_point, use_contrib_qdq);
    MakeTestInput<float>(builder, kFusedMatMulInputB, inputs[1]);
    const auto params_b = GetTestInputQuantParams<QType>(inputs[1]);
    const auto b = AddQDQNodePair<QType>(builder, "qdq_input_b", kFusedMatMulInputB,
                                         params_b.scale, params_b.zero_point, use_contrib_qdq);
    BuildFusedMatMulNode(builder, spec, a, b, "op_output");
    const auto& y = output_qparams.at(0);
    AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_output", "op_output",
                                                 y.scale, y.zero_point, use_contrib_qdq);
  };
}

inline ProviderOptions MakeFusedMatMulQDQProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

template <typename QType>
void AssertFusedMatMulQDQGraph(const nlohmann::json& json, const FusedMatMulSpec& spec,
                               const std::array<TestInputDef<float>, 2>& inputs,
                               const QuantParams<QType>& output_params) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto dtype = std::is_same_v<QType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;

  const auto assert_pair = [&](const std::string& source, const std::string& quantized, const std::string& dequantized,
                               const std::vector<int64_t>& shape, const QuantParams<QType>& params,
                               Qnn_TensorType_t source_kind, Qnn_TensorType_t result_kind) {
    const auto* quantize = static_cast<const nlohmann::json*>(nullptr);
    const auto* dequantize = static_cast<const nlohmann::json*>(nullptr);
    for (const auto& node : nodes) {
      if (node.at("type") == QNN_OP_QUANTIZE && node.at("output_names") == nlohmann::json::array({quantized})) {
        ASSERT_EQ(quantize, nullptr);
        quantize = &node;
      }
      if (node.at("type") == QNN_OP_DEQUANTIZE && node.at("output_names") == nlohmann::json::array({dequantized})) {
        ASSERT_EQ(dequantize, nullptr);
        dequantize = &node;
      }
    }
    ASSERT_NE(quantize, nullptr);
    ASSERT_NE(dequantize, nullptr);
    EXPECT_EQ(quantize->at("input_names"), nlohmann::json::array({source}));
    EXPECT_EQ(dequantize->at("input_names"), nlohmann::json::array({quantized}));
    AssertFusedMatMulFloatTensor(tensors.at(source), shape, QNN_DATATYPE_FLOAT_32, source_kind);
    AssertFusedMatMulFloatTensor(tensors.at(dequantized), shape, QNN_DATATYPE_FLOAT_32, result_kind);
    const auto& tensor = tensors.at(quantized);
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
    EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(tensor.at("data_type"), dtype);
    const auto& quant = tensor.at("quant_params");
    EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
    EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
  };
  ASSERT_NO_FATAL_FAILURE(assert_pair(kFusedMatMulInputA, "qdq_input_a_q_out", "qdq_input_a_dq_out",
                                      spec.a_shape, GetTestInputQuantParams<QType>(inputs[0]),
                                      QNN_TENSOR_TYPE_APP_WRITE, QNN_TENSOR_TYPE_NATIVE));
  ASSERT_NO_FATAL_FAILURE(assert_pair(kFusedMatMulInputB, "qdq_input_b_q_out", "qdq_input_b_dq_out",
                                      spec.b_shape, GetTestInputQuantParams<QType>(inputs[1]),
                                      QNN_TENSOR_TYPE_APP_WRITE, QNN_TENSOR_TYPE_NATIVE));
  ASSERT_NO_FATAL_FAILURE(assert_pair("op_output", "qdq_output_q_out", "qdq_output_dq_out",
                                      spec.output_shape, output_params,
                                      QNN_TENSOR_TYPE_NATIVE, QNN_TENSOR_TYPE_APP_READ));
  ASSERT_NO_FATAL_FAILURE(
      AssertFusedMatMulGraph(json, spec, {"qdq_input_a_dq_out", "qdq_input_b_dq_out"}, "op_output"));
}

}  // namespace onnxruntime::test
