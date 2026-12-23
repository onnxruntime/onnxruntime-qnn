// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/asin_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/atan_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/cos_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sin_specs.h"

namespace onnxruntime::test {

inline constexpr std::array<int64_t, 3> kUnaryQDQShape{1, 2, 3};

inline TestInputDef<float> MakeAtanInput() {
  return TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(kAtanInputMin, kAtanInputMax, 6));
}

inline TestInputDef<float> MakeAsinInput() {
  return TestInputDef<float>({1, 2, 3}, false, GetFloatDataInRange(kAsinInputMin, kAsinInputMax, 6));
}

inline TestInputDef<float> MakeSinInput() {
  return TestInputDef<float>({1, 2, 3}, false, kSinInputMin, kSinInputMax);
}

inline TestInputDef<float> MakeCosInput(bool inaccurate_fixed) {
  const auto& data = inaccurate_fixed ? kCosInaccurateFixedInput : kCosInput;
  return TestInputDef<float>({1, 2, 3}, false, std::vector<float>(data.begin(), data.end()));
}

inline void RecordUnaryInputData(const ModelTestBuilder& builder, const char* name, const char* property) {
  const auto& tensor = builder.feeds_.at(name);
  const auto* begin = tensor.GetTensorData<float>();
  const auto count = tensor.GetTensorTypeAndShapeInfo().GetElementCount();
  ::testing::Test::RecordProperty(property, nlohmann::json(std::vector<float>(begin, begin + count)).dump());
}

inline GetTestModelFn BuildUnaryFp32Model(const std::string& op, const TestInputDef<float>& input) {
  auto build = BuildOpTestCase<float>(op + "_node", op, {input}, {}, {});
  return [build](ModelTestBuilder& builder) {
    build(builder);
    RecordUnaryInputData(builder, "input_defs_1_0", "fp32_input_data");
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildUnaryQDQModel(const std::string& op, const TestInputDef<float>& input,
                                                       QuantParams<QuantType>& observed_output) {
  auto build = BuildQDQOpTestCase<QuantType>(op + "_node", op, {input}, {}, {}, kOnnxDomain,
                                             std::is_same_v<QuantType, uint16_t>);
  const auto input_params = GetTestInputQuantParams<QuantType>(input);
  return [build, input_params, &observed_output](ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    observed_output = output_params[0];
    build(builder, output_params);
    RecordUnaryInputData(builder, "quant_input_defs_0", "qdq_input_data");
    ::testing::Test::RecordProperty("input_scale", nlohmann::json(input_params.scale).dump());
    ::testing::Test::RecordProperty("input_zero_point", static_cast<int>(input_params.zero_point));
    ::testing::Test::RecordProperty("output_scale", nlohmann::json(observed_output.scale).dump());
    ::testing::Test::RecordProperty("output_zero_point", static_cast<int>(observed_output.zero_point));
  };
}

inline void ReadUnaryQDQGraph(const std::filesystem::path& dir, const char* qnn_op, nlohmann::json& graph) {
  size_t matches = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const auto path = entry.path();
    if (!entry.is_regular_file() || path.extension() != ".json" ||
        path.filename().string().find("_tensor_log.") != std::string::npos) continue;
    std::ifstream stream(path);
    ASSERT_TRUE(stream.good()) << path;
    const auto candidate = nlohmann::json::parse(stream);
    const auto& nodes = candidate.at("graph").at("nodes");
    for (const auto& node : nodes) {
      if (node.at("type") == qnn_op) {
        ++matches;
        graph = candidate;
        break;
      }
    }
  }
  ASSERT_EQ(matches, 1u) << "Expected a unique graph containing " << qnn_op << " in " << dir;
}

template <typename QuantType>
inline void AssertUnaryQDQGraph(const nlohmann::json& root, const char* qnn_op,
                                const QuantParams<QuantType>& input_params,
                                const QuantParams<QuantType>& output_params) {
  using Json = nlohmann::json;
  const auto& graph = root.at("graph");
  const auto& tensors = graph.at("tensors");
  std::map<std::string, const Json*> producers;
  const Json* unary = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == qnn_op) {
      ASSERT_EQ(unary, nullptr) << qnn_op;
      unary = &node;
    }
    for (const auto& output : node.at("output_names")) {
      ASSERT_TRUE(producers.emplace(output.get<std::string>(), &node).second) << output;
    }
  }
  ASSERT_NE(unary, nullptr) << qnn_op;
  ASSERT_EQ(unary->at("input_names").size(), 1u);
  ASSERT_EQ(unary->at("output_names").size(), 1u);
  const auto quantized_input = unary->at("input_names").at(0).get<std::string>();
  const auto quantized_output = unary->at("output_names").at(0).get<std::string>();
  EXPECT_NE(quantized_input, quantized_output);

  constexpr auto dtype = std::is_same_v<QuantType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto assert_encoding = [&](const std::string& name, const QuantParams<QuantType>& expected) {
    ASSERT_TRUE(tensors.contains(name)) << name;
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("dims"), Json(kUnaryQDQShape)) << name;
    EXPECT_EQ(tensor.at("data_type"), dtype) << name;
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED) << name;
    ASSERT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) << name;
    EXPECT_EQ(params.at("scale_offset").at("scale"), Json(expected.scale)) << name;
    EXPECT_EQ(params.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point)) << name;
  };
  ASSERT_NO_FATAL_FAILURE(assert_encoding(quantized_input, input_params));
  ASSERT_NO_FATAL_FAILURE(assert_encoding(quantized_output, output_params));

  const auto q = producers.find(quantized_input);
  ASSERT_NE(q, producers.end());
  ASSERT_EQ(q->second->at("type"), QNN_OP_QUANTIZE);
  EXPECT_EQ(q->second->at("input_names"), Json::array({"quant_input_defs_0"}));
  EXPECT_EQ(q->second->at("output_names"), Json::array({quantized_input}));
  const auto dq = producers.find("qdq_out_dq_out");
  ASSERT_NE(dq, producers.end());
  ASSERT_EQ(dq->second->at("type"), QNN_OP_DEQUANTIZE);
  EXPECT_EQ(dq->second->at("input_names"), Json::array({quantized_output}));
  EXPECT_EQ(dq->second->at("output_names"), Json::array({"qdq_out_dq_out"}));

  const auto assert_io = [&](const char* name, Qnn_TensorType_t type) {
    ASSERT_TRUE(tensors.contains(name)) << name;
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("type"), type) << name;
    EXPECT_EQ(tensor.at("dims"), Json(kUnaryQDQShape)) << name;
    EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_FLOAT_32) << name;
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED) << name;
  };
  ASSERT_NO_FATAL_FAILURE(assert_io("quant_input_defs_0", QNN_TENSOR_TYPE_APP_WRITE));
  ASSERT_NO_FATAL_FAILURE(assert_io("qdq_out_dq_out", QNN_TENSOR_TYPE_APP_READ));
}

}  // namespace onnxruntime::test
