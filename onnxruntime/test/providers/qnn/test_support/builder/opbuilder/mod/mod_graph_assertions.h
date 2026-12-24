// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#endif
#include "test/providers/qnn/test_support/builder/opbuilder/mod/mod_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline void AssertModGraph(const nlohmann::json& json, const ModSpec& spec,
                           const std::string& dividend_name, const std::string& divisor_name,
                           const std::string& output_name) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  // BaseOp narrows each dynamic INT64 input. Mod then casts both inputs to
  // FLOAT32 for a - b * floor(a / b), and casts the result back to INT64.
  ASSERT_EQ(nodes.size(), spec.divisor_is_initializer ? 8u : 9u);
  std::vector<const nlohmann::json*> casts;
  for (const auto& item : nodes.items()) {
    if (item.value().at("type") == "Cast") casts.push_back(&item.value());
  }
  ASSERT_EQ(casts.size(), spec.divisor_is_initializer ? 4u : 5u);

  const auto find_node = [&](const std::string& type) -> const nlohmann::json* {
    const nlohmann::json* found = nullptr;
    size_t count = 0;
    for (const auto& item : nodes.items()) {
      if (item.value().at("type") == type) {
        found = &item.value();
        ++count;
      }
    }
    EXPECT_EQ(count, 1u) << type;
    return count == 1 ? found : nullptr;
  };
  const auto find_cast = [&](const std::string& output) -> const nlohmann::json* {
    const nlohmann::json* found = nullptr;
    size_t count = 0;
    for (const auto* cast : casts) {
      if (cast->at("output_names") == nlohmann::json(std::vector<std::string>{output})) {
        found = cast;
        ++count;
      }
    }
    EXPECT_EQ(count, 1u) << output;
    return count == 1 ? found : nullptr;
  };
  const auto check_tensor = [&](const std::string& name, Qnn_DataType_t dtype,
                                const std::vector<uint32_t>& shape, Qnn_TensorType_t type) {
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("data_type"), static_cast<uint32_t>(dtype)) << name;
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape)) << name;
    EXPECT_EQ(tensor.at("type"), static_cast<uint32_t>(type)) << name;
  };
  const std::vector<uint32_t> output_shape{1, 4, 5};
  const std::vector<uint32_t> divisor_shape{1, 5};
  check_tensor(dividend_name, QNN_DATATYPE_INT_64, output_shape, QNN_TENSOR_TYPE_APP_WRITE);
  check_tensor(output_name, QNN_DATATYPE_INT_64, output_shape, QNN_TENSOR_TYPE_APP_READ);
  check_tensor(divisor_name, spec.divisor_is_initializer ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_INT_64,
               divisor_shape, spec.divisor_is_initializer ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE);

  const auto* div = find_node("ElementWiseDivide");
  const auto* floor = find_node("ElementWiseFloor");
  const auto* mul = find_node("ElementWiseMultiply");
  const auto* sub = find_node("ElementWiseSubtract");
  ASSERT_NE(div, nullptr);
  ASSERT_NE(floor, nullptr);
  ASSERT_NE(mul, nullptr);
  ASSERT_NE(sub, nullptr);
  ASSERT_EQ(div->at("input_names").size(), 2u);
  ASSERT_EQ(div->at("output_names").size(), 1u);
  ASSERT_EQ(floor->at("output_names").size(), 1u);
  ASSERT_EQ(mul->at("output_names").size(), 1u);
  ASSERT_EQ(sub->at("output_names").size(), 1u);
  const auto float_a = div->at("input_names").at(0).get<std::string>();
  const auto float_b = div->at("input_names").at(1).get<std::string>();
  const auto div_out = div->at("output_names").at(0).get<std::string>();
  const auto floor_out = floor->at("output_names").at(0).get<std::string>();
  const auto mul_out = mul->at("output_names").at(0).get<std::string>();
  const auto sub_out = sub->at("output_names").at(0).get<std::string>();
  EXPECT_EQ(floor->at("input_names"), nlohmann::json(std::vector<std::string>{div_out}));
  EXPECT_EQ(mul->at("input_names"), nlohmann::json(std::vector<std::string>{float_b, floor_out}));
  EXPECT_EQ(sub->at("input_names"), nlohmann::json(std::vector<std::string>{float_a, mul_out}));
  for (const auto& name : {float_a, div_out, floor_out, mul_out, sub_out}) {
    check_tensor(name, QNN_DATATYPE_FLOAT_32, output_shape, QNN_TENSOR_TYPE_NATIVE);
  }
  check_tensor(float_b, QNN_DATATYPE_FLOAT_32, divisor_shape, QNN_TENSOR_TYPE_NATIVE);

  const auto* cast_a = find_cast(float_a);
  const auto* cast_b = find_cast(float_b);
  const auto* output_cast = find_cast(output_name);
  ASSERT_NE(cast_a, nullptr);
  ASSERT_NE(cast_b, nullptr);
  ASSERT_NE(output_cast, nullptr);
  ASSERT_EQ(cast_a->at("input_names").size(), 1u);
  ASSERT_EQ(cast_b->at("input_names").size(), 1u);
  const auto narrowed_a = cast_a->at("input_names").at(0).get<std::string>();
  const auto* narrow_a_cast = find_cast(narrowed_a);
  ASSERT_NE(narrow_a_cast, nullptr);
  EXPECT_EQ(narrow_a_cast->at("input_names"), nlohmann::json(std::vector<std::string>{dividend_name}));
  check_tensor(narrowed_a, QNN_DATATYPE_INT_32, output_shape, QNN_TENSOR_TYPE_NATIVE);
  EXPECT_EQ(output_cast->at("input_names"), nlohmann::json(std::vector<std::string>{sub_out}));

  const auto narrowed_b = cast_b->at("input_names").at(0).get<std::string>();
  if (spec.divisor_is_initializer) {
    EXPECT_EQ(narrowed_b, divisor_name);
  } else {
    const auto* narrow_b_cast = find_cast(narrowed_b);
    ASSERT_NE(narrow_b_cast, nullptr);
    EXPECT_EQ(narrow_b_cast->at("input_names"), nlohmann::json(std::vector<std::string>{divisor_name}));
    check_tensor(narrowed_b, QNN_DATATYPE_INT_32, divisor_shape, QNN_TENSOR_TYPE_NATIVE);
  }
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
inline void AssertModGraph(qnn::QnnModelWrapper& wrapper, const ModSpec& spec) {
  ASSERT_NO_FATAL_FAILURE(AssertModGraph(wrapper.GetQnnJSONGraph(), spec, "dividend", "divisor", "output"));
  if (spec.divisor_is_initializer) {
    const auto& tensor = wrapper.GetQnnTensorWrapper("divisor").GetQnnTensor();
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    std::vector<int32_t> expected;
    expected.reserve(spec.divisor.size());
    for (const auto value : spec.divisor) expected.push_back(static_cast<int32_t>(value));
    ASSERT_EQ(buffer.dataSize, expected.size() * sizeof(int32_t));
    ASSERT_NE(buffer.data, nullptr);
    EXPECT_EQ(std::memcmp(buffer.data, expected.data(), buffer.dataSize), 0);
  }
}
#endif

}  // namespace onnxruntime::test
