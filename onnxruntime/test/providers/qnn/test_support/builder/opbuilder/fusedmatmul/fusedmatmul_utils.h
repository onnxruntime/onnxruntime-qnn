// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_specs.h"

// Component and direct Snapshot tests define QNN_FUSED_MAT_MUL_BUILDER_TEST around this include to
// exercise the internal op builder with a fake ORT graph. Accuracy and Session Snapshot tests define
// QNN_FUSED_MAT_MUL_SESSION_TEST to build ONNX models for real ORT sessions. Both groups share
// the case specs and AssertFusedMatMulGraph.
#if defined(QNN_FUSED_MAT_MUL_BUILDER_TEST)
#include <cstring>
#include <utility>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#elif defined(QNN_FUSED_MAT_MUL_SESSION_TEST)
#include <functional>
#include <numeric>
#include <utility>

#include "test/providers/qnn/qnn_test_utils.h"
#endif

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
inline void AssertFusedMatMulGraph(const nlohmann::json& json, const FusedMatMulSpec& spec,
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

#if defined(QNN_FUSED_MAT_MUL_BUILDER_TEST)

inline void BuildFusedMatMulBuilderModel(qnn::QnnModelWrapper& wrapper, OpBuilderTestContext& ctx,
                                         const FusedMatMulSpec& spec) {
  const auto* builder = qnn::GetOpBuilder("FusedMatMul");
  ASSERT_NE(builder, nullptr);

  const auto dtype = spec.data == FusedMatMulData::Fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                                        : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  FakeValueInfo input_a{kFusedMatMulInputA, dtype, spec.a_shape, nullptr, nullptr, {}};
  FakeValueInfo input_b{kFusedMatMulInputB, dtype, spec.b_shape, nullptr, nullptr, {}};
  FakeValueInfo output{kFusedMatMulOutput, dtype, spec.output_shape, nullptr, nullptr, {}};
  const float alpha = spec.alpha;
  // The generic fake graph's attribute decoder handles integer, string, and
  // integer-array payloads. Provide alpha's float payload only in this mock.
  FakeOpAttr alpha_attr{"alpha", OrtOpAttrType::ORT_OP_ATTR_FLOAT, {}, 0, {}};
  static_assert(sizeof(alpha_attr.int64_value) >= sizeof(alpha));
  std::memcpy(&alpha_attr.int64_value, &alpha, sizeof(alpha));
  auto trans_a = FakeOpAttr::MakeInt64("transA", spec.trans_a);
  auto trans_b = FakeOpAttr::MakeInt64("transB", spec.trans_b);
  auto batch_a = FakeOpAttr::MakeInt64("transBatchA", !spec.batch_perm_a.empty());
  auto batch_b = FakeOpAttr::MakeInt64("transBatchB", !spec.batch_perm_b.empty());
  FakeNode node{kFusedMatMulNode, "FusedMatMul", "com.microsoft", 1, {&input_a, &input_b}, {&output}, {{trans_a.name, &trans_a}, {trans_b.name, &trans_b}, {batch_a.name, &batch_a}, {batch_b.name, &batch_b}, {alpha_attr.name, &alpha_attr}}};

  OrtApi api{};
  InstallFakeGraphApiStubs(api);
  api.ReadOpAttr = [](const OrtOpAttr* attr, OrtOpAttrType type, void* buffer,
                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
    const auto& fake = *reinterpret_cast<const FakeOpAttr*>(attr);
    if (type != fake.type || (type != OrtOpAttrType::ORT_OP_ATTR_FLOAT && type != OrtOpAttrType::ORT_OP_ATTR_INT)) {
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Unexpected FusedMatMul attribute type");
    }
    *out_size = type == OrtOpAttrType::ORT_OP_ATTR_FLOAT ? sizeof(float) : sizeof(int64_t);
    if (buffer != nullptr) {
      if (buffer_size < *out_size) {
        return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "FusedMatMul attribute buffer is too small");
      }
      std::memcpy(buffer, &fake.int64_value, *out_size);
    }
    return nullptr;
  };

  OrtGlobalApiOverride scoped_api(&api);
  OrtNodeUnit unit(node.AsNode(), api);
  const auto status = builder->AddToModelBuilder(wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

inline void AssertFusedMatMulAlphaConstant(qnn::QnnModelWrapper& wrapper, const FusedMatMulSpec& spec) {
  if (spec.alpha == 1.0f) {
    return;
  }
  for (const auto& node : wrapper.GetQnnJSONGraph().at("graph").at("nodes")) {
    if (node.at("type") != QNN_OP_ELEMENT_WISE_MULTIPLY) {
      continue;
    }
    const auto name = node.at("input_names").at(1).get<std::string>();
    ASSERT_TRUE(wrapper.IsQnnTensorWrapperExist(name));
    // Ordinary static bytes are not included in JSON. Check the actual buffer
    // attached to the multiplier that the graph oracle just verified.
    const auto& tensor = wrapper.GetQnnTensorWrapper(name).GetQnnTensor();
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    ASSERT_NE(buffer.data, nullptr);
    if (spec.data == FusedMatMulData::Fp16) {
      uint16_t bits{};
      ASSERT_EQ(buffer.dataSize, sizeof(bits));
      std::memcpy(&bits, buffer.data, sizeof(bits));
      EXPECT_EQ(bits, Ort::Float16_t(spec.alpha).val);
    } else {
      float value{};
      ASSERT_EQ(buffer.dataSize, sizeof(value));
      std::memcpy(&value, buffer.data, sizeof(value));
      EXPECT_FLOAT_EQ(value, spec.alpha);
    }
    return;
  }
  FAIL() << "No emitted alpha multiplier";
}

#elif defined(QNN_FUSED_MAT_MUL_SESSION_TEST)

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
  ASSERT_NO_FATAL_FAILURE(AssertFusedMatMulGraph(json, spec, {"qdq_input_a_dq_out", "qdq_input_b_dq_out"}, "op_output"));
}

#endif  // focused tier support

}  // namespace onnxruntime::test
