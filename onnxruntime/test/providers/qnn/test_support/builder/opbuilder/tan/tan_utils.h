// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/test_support/builder/opbuilder/tan/tan_specs.h"

#if defined(QNN_TAN_G06_SESSION_HELPERS)
#include "test/providers/qnn/qnn_test_utils.h"
#endif

namespace onnxruntime::test {

struct TanBoundaryEncoding {
  Qnn_DataType_t dtype;
  float scale;
  int32_t offset;
};

inline void AssertTanGraph(const nlohmann::json& root, bool direct,
                           const std::optional<TanBoundaryEncoding>& input_encoding = std::nullopt,
                           const std::optional<TanBoundaryEncoding>& output_encoding = std::nullopt) {
  using Json = nlohmann::json;
  ASSERT_EQ(input_encoding.has_value(), output_encoding.has_value());
  const bool qdq = input_encoding.has_value();
  const auto& graph = root.at("graph");
  const auto& tensors = graph.at("tensors");
  const auto& nodes = graph.at("nodes");
  std::map<std::string, const Json*> producers;
  std::map<std::string, std::vector<const Json*>> ops;
  for (const auto& node : nodes) {
    const auto type = node.at("type").get<std::string>();
    ops[type].push_back(&node);
    for (const auto& output : node.at("output_names")) {
      ASSERT_TRUE(producers.emplace(output.get<std::string>(), &node).second) << output;
    }
  }
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_SIN].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_COS].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_DIVIDE].size(), 1u);
  const auto& sin = *ops[QNN_OP_ELEMENT_WISE_SIN][0];
  const auto& cos = *ops[QNN_OP_ELEMENT_WISE_COS][0];
  const auto& div = *ops[QNN_OP_ELEMENT_WISE_DIVIDE][0];
  ASSERT_EQ(sin.at("input_names").size(), 1u);
  ASSERT_EQ(cos.at("input_names").size(), 1u);
  ASSERT_EQ(sin.at("input_names"), cos.at("input_names"));
  ASSERT_EQ(sin.at("output_names").size(), 1u);
  ASSERT_EQ(cos.at("output_names").size(), 1u);
  ASSERT_EQ(div.at("output_names").size(), 1u);
  const auto sin_out = sin.at("output_names").at(0).get<std::string>();
  const auto cos_out = cos.at("output_names").at(0).get<std::string>();
  EXPECT_NE(sin_out, cos_out);
  EXPECT_EQ(div.at("input_names"), (Json::array({sin_out, cos_out})));

  const auto assert_float = [&](const std::string& name, bool fp32) {
    ASSERT_TRUE(tensors.contains(name)) << name;
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("dims"), Json(kTanShape)) << name;
    const auto dtype = tensor.at("data_type").get<uint32_t>();
    EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 ||
                (!fp32 && (dtype == QNN_DATATYPE_FLOAT_16 || dtype == QNN_DATATYPE_BFLOAT_16)))
        << name;
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED) << name;
  };
  const std::string input = qdq ? "quant_input_defs_0" : "input_defs_1_0";
  const std::string output = qdq ? "qdq_out_dq_out" : "Y";
  const auto core_input = sin.at("input_names").at(0).get<std::string>();
  const auto core_output = div.at("output_names").at(0).get<std::string>();
  for (const auto& tensor_name : {core_input, sin_out, cos_out, core_output}) {
    ASSERT_NO_FATAL_FAILURE(assert_float(tensor_name, direct));
  }
  EXPECT_EQ(tensors.at(sin_out).at("data_type"), tensors.at(core_input).at("data_type"));
  EXPECT_EQ(tensors.at(cos_out).at("data_type"), tensors.at(core_input).at("data_type"));
  ASSERT_NO_FATAL_FAILURE(assert_float(input, true));
  ASSERT_NO_FATAL_FAILURE(assert_float(output, true));
  EXPECT_EQ(tensors.at(input).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at(output).at("type"), QNN_TENSOR_TYPE_APP_READ);

  // The optional FP32/BF16 wrappers are real graph edges. Follow only a
  // one-input floating precision conversion and verify each tensor it joins.
  const auto assert_precision_path = [&](std::string& name) {
    if (direct) return;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto it = producers.find(name);
      if (it == producers.end()) return;
      const auto& node = *it->second;
      if (node.at("type") != QNN_OP_CAST && node.at("type") != QNN_OP_CONVERT) return;
      ASSERT_EQ(node.at("input_names").size(), 1u);
      ASSERT_EQ(node.at("output_names"), Json::array({name}));
      const auto predecessor = node.at("input_names").at(0).get<std::string>();
      ASSERT_NO_FATAL_FAILURE(assert_float(name, false));
      ASSERT_NO_FATAL_FAILURE(assert_float(predecessor, false));
      EXPECT_NE(tensors.at(name).at("data_type"), tensors.at(predecessor).at("data_type"));
      name = predecessor;
    }
    FAIL() << "Cyclic Tan precision conversion path";
  };

  auto upstream = core_input;
  auto downstream = output;
  ASSERT_NO_FATAL_FAILURE(assert_precision_path(upstream));
  ASSERT_NO_FATAL_FAILURE(assert_precision_path(downstream));
  if (!qdq) {
    EXPECT_EQ(upstream, input);
    EXPECT_EQ(downstream, core_output);
    return;
  }

  const auto assert_boundary = [&](std::string& current, const TanBoundaryEncoding& expected) {
    const auto dq = producers.find(current);
    ASSERT_NE(dq, producers.end()) << current;
    ASSERT_EQ(dq->second->at("type"), QNN_OP_DEQUANTIZE);
    ASSERT_EQ(dq->second->at("input_names").size(), 1u);
    ASSERT_EQ(dq->second->at("output_names"), Json::array({current}));
    ASSERT_NO_FATAL_FAILURE(assert_float(current, false));
    const auto fixed = dq->second->at("input_names").at(0).get<std::string>();
    const auto q = producers.find(fixed);
    ASSERT_NE(q, producers.end()) << fixed;
    ASSERT_EQ(q->second->at("type"), QNN_OP_QUANTIZE);
    ASSERT_EQ(q->second->at("input_names").size(), 1u);
    ASSERT_EQ(q->second->at("output_names"), Json::array({fixed}));
    const auto& tensor = tensors.at(fixed);
    EXPECT_EQ(tensor.at("dims"), Json(kTanShape));
    EXPECT_EQ(tensor.at("data_type"), expected.dtype);
    const auto& encoding = tensor.at("quant_params");
    EXPECT_EQ(encoding.at("definition"), QNN_DEFINITION_DEFINED);
    ASSERT_EQ(encoding.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_EQ(encoding.at("scale_offset").at("scale"), Json(expected.scale));
    EXPECT_EQ(encoding.at("scale_offset").at("offset"), expected.offset);
    current = q->second->at("input_names").at(0).get<std::string>();
    ASSERT_NO_FATAL_FAILURE(assert_float(current, false));
    ASSERT_NO_FATAL_FAILURE(assert_precision_path(current));
  };
  ASSERT_NO_FATAL_FAILURE(assert_boundary(upstream, *input_encoding));
  ASSERT_NO_FATAL_FAILURE(assert_boundary(downstream, *output_encoding));
  EXPECT_EQ(upstream, input);
  EXPECT_EQ(downstream, core_output);
}

#if defined(QNN_TAN_G06_SESSION_HELPERS)

inline void ReadTanGraph(const std::filesystem::path& dir, nlohmann::json& graph) {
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
      if (node.at("type") == QNN_OP_ELEMENT_WISE_DIVIDE) {
        ++matches;
        graph = candidate;
        break;
      }
    }
  }
  ASSERT_EQ(matches, 1u) << "Expected a unique graph containing Tan lowering in " << dir;
}

inline TestInputDef<float> MakeTanInput(bool qdq) {
  const std::vector<int64_t> shape(kTanShape.begin(), kTanShape.end());
  if (qdq) return TestInputDef<float>(shape, false, kTanQDQMin, kTanQDQMax);
  return TestInputDef<float>(shape, false, std::vector<float>(kTanFp32Data.begin(), kTanFp32Data.end()));
}

inline void RecordTanInputData(const ModelTestBuilder& builder, const char* name, const char* property) {
  const auto& tensor = builder.feeds_.at(name);
  const auto* begin = tensor.GetTensorData<float>();
  ::testing::Test::RecordProperty(property, nlohmann::json(std::vector<float>(begin, begin + kTanFp32Data.size())).dump());
}

inline GetTestModelFn BuildTanFp32Model(const TestInputDef<float>& input) {
  auto build = BuildOpTestCase<float>("Tan_node", "Tan", {input}, {}, {});
  return [build](ModelTestBuilder& builder) {
    build(builder);
    RecordTanInputData(builder, "input_defs_1_0", "fp32_input_data");
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildTanQDQModel(const TestInputDef<float>& input, QuantParams<QuantType>& observed_output) {
  auto build = BuildQDQOpTestCase<QuantType>("Tan_node", "Tan", {input}, {}, {}, kOnnxDomain, std::is_same_v<QuantType, uint16_t>);
  const auto input_params = GetTestInputQuantParams<QuantType>(input);
  return [build, input_params, &observed_output](ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_params) {
    ASSERT_EQ(output_params.size(), 1u);
    observed_output = output_params[0];
    build(builder, output_params);
    RecordTanInputData(builder, "quant_input_defs_0", "qdq_input_data");
    ::testing::Test::RecordProperty("input_scale", nlohmann::json(input_params.scale).dump());
    ::testing::Test::RecordProperty("input_zero_point", static_cast<int>(input_params.zero_point));
    ::testing::Test::RecordProperty("output_scale", nlohmann::json(observed_output.scale).dump());
    ::testing::Test::RecordProperty("output_zero_point", static_cast<int>(observed_output.zero_point));
  };
}

template <typename QuantType>
inline TanBoundaryEncoding MakeTanBoundaryEncoding(const QuantParams<QuantType>& params) {
  return {std::is_same_v<QuantType, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8,
          params.scale, -static_cast<int32_t>(params.zero_point)};
}

#endif  // defined(QNN_TAN_G06_SESSION_HELPERS)

}  // namespace onnxruntime::test
