// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include <utility>
#include <vector>

#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
// MockNodeUnit uses the mock helpers with translation-unit-local linkage.
namespace {
inline MockNodeUnit MakeBernoulliNode(const BernoulliSpec& spec) {
  std::vector<FakeOpAttr> attributes;
  if (spec.dtype.has_value()) {
    attributes.push_back(FakeOpAttr::MakeInt64("dtype", *spec.dtype));
  }
  const auto output_dtype = spec.dtype.has_value() ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                                                   : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  return MakeMockNodeUnit("Bernoulli",
                          {MakeMockIODef("prob", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.shape)},
                          {MakeMockIODef("out", output_dtype, spec.shape)},
                          "Bernoulli", "", spec.opset, 0, std::move(attributes));
}
}  // namespace
#endif

inline void AssertBernoulliHtpGraph(const nlohmann::json& json, const BernoulliSpec& spec) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  ASSERT_EQ(nodes.size(), 4u);
  const auto find_op = [&nodes](const char* type) {
    return std::find_if(nodes.cbegin(), nodes.cend(), [type](const auto& node) {
      return node.at("type") == type;
    });
  };
  const auto random = find_op(QNN_OP_RANDOM_UNIFORM_LIKE);
  const auto dequantize = find_op(QNN_OP_DEQUANTIZE);
  const auto compare = find_op(QNN_OP_ELEMENT_WISE_LESS);
  const auto cast = find_op(QNN_OP_CAST);
  ASSERT_NE(random, nodes.cend());
  ASSERT_NE(dequantize, nodes.cend());
  ASSERT_NE(compare, nodes.cend());
  ASSERT_NE(cast, nodes.cend());

  ASSERT_EQ(random->at("input_names").size(), 1u);  // Shape input with no seed.
  ASSERT_EQ(random->at("output_names").size(), 1u);
  ASSERT_EQ(dequantize->at("output_names").size(), 1u);
  ASSERT_EQ(compare->at("output_names").size(), 1u);
  const auto shape = random->at("input_names").at(0).get<std::string>();
  const auto quantized = random->at("output_names").at(0).get<std::string>();
  const auto uniform = dequantize->at("output_names").at(0).get<std::string>();
  const auto mask = compare->at("output_names").at(0).get<std::string>();
  AssertQnnGraphNode(*dequantize, QNN_OP_DEQUANTIZE, {quantized}, {uniform});
  AssertQnnGraphNode(*compare, QNN_OP_ELEMENT_WISE_LESS, {uniform, "prob"}, {mask});
  AssertQnnGraphNode(*cast, QNN_OP_CAST, {mask}, {"out"});

  const auto& range = random->at("scalar_params");
  const auto float_type = std::to_string(QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(range.at(QNN_OP_RANDOM_UNIFORM_LIKE_PARAM_LOW).at(float_type), 0.0f);
  EXPECT_EQ(range.at(QNN_OP_RANDOM_UNIFORM_LIKE_PARAM_HIGH).at(float_type), 1.0f);
  AssertQnnGraphTensor(tensors.at(shape), {static_cast<int64_t>(spec.shape.size())}, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(tensors.at(shape).at("type"), QNN_TENSOR_TYPE_STATIC);
  AssertQnnGraphTensor(tensors.at(quantized), spec.shape, QNN_DATATYPE_UFIXED_POINT_8);
  const auto& quantization = tensors.at(quantized).at("quant_params");
  EXPECT_EQ(quantization.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(quantization.at("scale_offset").at("scale").get<float>(), 1.0f / 255.0f);
  EXPECT_EQ(quantization.at("scale_offset").at("offset"), 0);
  AssertQnnGraphTensor(tensors.at(uniform), spec.shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at("prob"), spec.shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(mask), spec.shape, QNN_DATATYPE_BOOL_8);
  const auto output_type = spec.dtype.has_value() ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32;
  AssertQnnGraphTensor(tensors.at("out"), spec.shape, output_type);
  EXPECT_EQ(tensors.at("out").at("type"), QNN_TENSOR_TYPE_APP_READ);
}

}  // namespace onnxruntime::test
