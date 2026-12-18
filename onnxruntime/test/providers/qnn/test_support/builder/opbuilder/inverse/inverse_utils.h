// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"

#include "test/providers/qnn/test_support/builder/opbuilder/inverse/inverse_specs.h"

// Full ORT sessions and direct QNN mocks have separate header boundaries.
// Session tiers opt in to the shared model helpers before including utils.
#if !defined(ORT_MINIMAL_BUILD) && defined(QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT)
#include "test/providers/qnn/qnn_test_utils.h"
#endif

namespace onnxruntime {
namespace test {

// Read the graph emitted by session compilation, excluding per-tensor logs.
// Missing or ambiguous partitions fail even when a numerical check passes.
inline void ReadInverseQnnGraphDump(const std::filesystem::path& directory,
                                    nlohmann::json& graph) {
  ASSERT_TRUE(std::filesystem::is_directory(directory)) << directory;
  std::vector<std::filesystem::path> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      graphs.push_back(entry.path());
    }
  }
  ASSERT_EQ(graphs.size(), 1u) << "Expected exactly one QNN graph JSON dump in " << directory;
  std::ifstream input(graphs[0]);
  ASSERT_TRUE(input.good()) << graphs[0];
  graph = nlohmann::json::parse(input);
  ASSERT_TRUE(graph.contains("graph"));
  ASSERT_TRUE(graph.at("graph").is_object());
}

// Inspect actual emitted edges rather than depending on generated node IDs.
// Framework-owned FP32/BF16 Convert nodes may sit on either boundary.
inline void AssertInverseGraph(const nlohmann::json& graph,
                               const std::vector<int64_t>& shape,
                               const std::string& expected_input = "",
                               const std::string& expected_output = "") {
  using Json = nlohmann::json;
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  std::map<std::string, std::vector<const Json*>> ops;
  std::map<std::string, const Json*> producers;
  for (const auto& node : nodes) {
    const auto type = node.at("type").get<std::string>();
    ASSERT_EQ(node.at("output_names").size(), 1u) << type;
    for (const auto& input : node.at("input_names")) {
      ASSERT_TRUE(tensors.contains(input.get<std::string>())) << input;
    }
    ASSERT_TRUE(tensors.contains(node.at("output_names").at(0).get<std::string>()));
    if (type == QNN_OP_CONVERT) {
      ASSERT_EQ(node.at("input_names").size(), 1u);
      const auto& input = tensors.at(node.at("input_names").at(0).get<std::string>());
      const auto& output = tensors.at(node.at("output_names").at(0).get<std::string>());
      EXPECT_EQ(input.at("dims"), output.at("dims"));
      for (const auto* tensor : {&input, &output}) {
        const auto dtype = tensor->at("data_type").get<uint32_t>();
        EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
        EXPECT_EQ(tensor->at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
      }
    }
    EXPECT_TRUE(type == QNN_OP_RESHAPE || type == QNN_OP_STRIDED_SLICE ||
                type == QNN_OP_ELEMENT_WISE_MULTIPLY || type == QNN_OP_ELEMENT_WISE_SUBTRACT ||
                type == QNN_OP_CONCAT || type == QNN_OP_ELEMENT_WISE_DIVIDE ||
                type == QNN_OP_CONVERT || type == QNN_OP_QUANTIZE || type == QNN_OP_DEQUANTIZE)
        << type;
    ops[node.at("type").get<std::string>()].push_back(&node);
    for (const auto& output : node.at("output_names")) {
      EXPECT_TRUE(producers.emplace(output.get<std::string>(), &node).second);
    }
  }
  ASSERT_EQ(ops[QNN_OP_RESHAPE].size(), 2u);
  ASSERT_EQ(ops[QNN_OP_STRIDED_SLICE].size(), 4u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_MULTIPLY].size(), 3u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_SUBTRACT].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_CONCAT].size(), 1u);
  ASSERT_EQ(ops[QNN_OP_ELEMENT_WISE_DIVIDE].size(), 1u);

  auto source = [&](std::string name) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      auto p = producers.find(name);
      if (p == producers.end() || p->second->at("type") != QNN_OP_CONVERT) break;
      EXPECT_EQ(p->second->at("input_names").size(), 1u);
      name = p->second->at("input_names").at(0).get<std::string>();
    }
    return name;
  };
  auto output = [](const Json& node) { return node.at("output_names").at(0).get<std::string>(); };
  auto inputs = [&](const Json& node) {
    std::vector<std::string> names;
    for (const auto& input : node.at("input_names")) names.push_back(source(input.get<std::string>()));
    return names;
  };
  const int64_t batches = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<>{}) / 4;
  const std::vector<int64_t> flat_shape{batches, 4};
  const std::vector<int64_t> column_shape{batches, 1};
  auto assert_tensor = [&](const std::string& name, const std::vector<int64_t>& dims) {
    const auto& tensor = tensors.at(name);
    EXPECT_EQ(tensor.at("dims"), Json(dims));
    const auto dtype = tensor.at("data_type").get<uint32_t>();
    EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  };
  std::array<std::string, 4> columns;
  std::array<bool, 4> seen{};
  std::string flattened;
  for (const auto* slice : ops[QNN_OP_STRIDED_SLICE]) {
    ASSERT_EQ(slice->at("input_names").size(), 1u);
    ASSERT_EQ(slice->at("output_names").size(), 1u);
    const auto& ranges = slice->at("tensor_params").at(QNN_OP_STRIDED_SLICE_PARAM_RANGES);
    ASSERT_EQ(ranges.size(), 1u);
    const auto range_it = ranges.begin();
    const auto& range = range_it.value();
    EXPECT_EQ(range.at("dims"), (Json{2, 3}));
    const auto& data = range.at("data");
    ASSERT_EQ(data.size(), 2u);
    const auto column = data.at(1).at(0).get<size_t>();
    ASSERT_LT(column, columns.size());
    EXPECT_FALSE(seen[column]);
    seen[column] = true;
    EXPECT_EQ(data, (Json{{0, 0, 1}, {column, column + 1, 1}}));
    for (const auto* mask : {QNN_OP_STRIDED_SLICE_PARAM_BEGIN_MASK, QNN_OP_STRIDED_SLICE_PARAM_END_MASK}) {
      const auto& scalar = slice->at("scalar_params").at(mask);
      EXPECT_EQ(scalar, (Json{{std::to_string(QNN_DATATYPE_UINT_32), 1}}));
    }
    const auto input = inputs(*slice).at(0);
    if (flattened.empty()) flattened = input;
    EXPECT_EQ(input, flattened);
    columns[column] = output(*slice);
    assert_tensor(columns[column], column_shape);
  }
  ASSERT_NE(producers.find(flattened), producers.end());
  EXPECT_EQ(producers.at(flattened)->at("type"), QNN_OP_RESHAPE);
  assert_tensor(flattened, flat_shape);
  const auto& input_reshape = *producers.at(flattened);
  ASSERT_EQ(input_reshape.at("input_names").size(), 1u);
  assert_tensor(input_reshape.at("input_names").at(0).get<std::string>(), shape);
  if (!expected_input.empty()) {
    EXPECT_EQ(inputs(input_reshape).at(0), expected_input);
  }

  const auto& determinant = *ops[QNN_OP_ELEMENT_WISE_SUBTRACT].at(0);
  const auto det_inputs = inputs(determinant);
  ASSERT_EQ(det_inputs.size(), 2u);
  for (size_t i = 0; i < det_inputs.size(); ++i) {
    ASSERT_NE(producers.find(det_inputs[i]), producers.end());
    const auto& product = *producers.at(det_inputs[i]);
    EXPECT_EQ(product.at("type"), QNN_OP_ELEMENT_WISE_MULTIPLY);
    EXPECT_EQ(inputs(product), (i == 0 ? std::vector<std::string>{columns[0], columns[3]}
                                       : std::vector<std::string>{columns[1], columns[2]}));
    assert_tensor(output(product), column_shape);
  }
  assert_tensor(output(determinant), column_shape);

  const auto& concat = *ops[QNN_OP_CONCAT].at(0);
  EXPECT_EQ(inputs(concat), (std::vector<std::string>{columns[3], columns[1], columns[2], columns[0]}));
  EXPECT_EQ(concat.at("scalar_params").at(QNN_OP_CONCAT_PARAM_AXIS),
            (Json{{std::to_string(QNN_DATATYPE_UINT_32), 1}}));
  assert_tensor(output(concat), flat_shape);
  const auto& divide = *ops[QNN_OP_ELEMENT_WISE_DIVIDE].at(0);
  const auto div_inputs = inputs(divide);
  ASSERT_EQ(div_inputs.size(), 2u);
  EXPECT_EQ(div_inputs[1], output(determinant));
  ASSERT_NE(producers.find(div_inputs[0]), producers.end());
  const auto& adjugate = *producers.at(div_inputs[0]);
  EXPECT_EQ(adjugate.at("type"), QNN_OP_ELEMENT_WISE_MULTIPLY);
  const auto adj_inputs = inputs(adjugate);
  ASSERT_EQ(adj_inputs.size(), 2u);
  EXPECT_EQ(adj_inputs[0], output(concat));
  assert_tensor(adj_inputs[1], {4});
  EXPECT_EQ(tensors.at(adj_inputs[1]).at("type"), QNN_TENSOR_TYPE_STATIC);
  assert_tensor(output(adjugate), flat_shape);
  assert_tensor(output(divide), flat_shape);

  const Json* output_reshape = nullptr;
  for (const auto* reshape : ops[QNN_OP_RESHAPE]) {
    if (inputs(*reshape) == std::vector<std::string>{output(divide)}) output_reshape = reshape;
  }
  ASSERT_NE(output_reshape, nullptr);
  ASSERT_EQ(output_reshape->at("output_names").size(), 1u);
  assert_tensor(output(*output_reshape), shape);
  if (!expected_output.empty()) {
    EXPECT_EQ(source(expected_output), output(*output_reshape));
  }
}

// Both direct Snapshot and numerical fallback retain the same FLOAT boundary.
inline void AssertInverseFloatGraph(const nlohmann::json& graph,
                                    const std::vector<int64_t>& shape,
                                    const std::string& input = "",
                                    const std::string& output = "") {
  ASSERT_NO_FATAL_FAILURE(AssertInverseGraph(graph, shape, input, output));
  size_t inputs = 0;
  size_t outputs = 0;
  const auto& tensors = graph.at("graph").at("tensors");
  for (const auto& tensor : tensors) {
    const auto type = tensor.at("type").get<uint32_t>();
    if (type != QNN_TENSOR_TYPE_APP_WRITE && type != QNN_TENSOR_TYPE_APP_READ) continue;
    inputs += type == QNN_TENSOR_TYPE_APP_WRITE;
    outputs += type == QNN_TENSOR_TYPE_APP_READ;
    EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
    EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
  EXPECT_EQ(inputs, 1u);
  EXPECT_EQ(outputs, 1u);
}

template <typename QuantParamsType>
inline void AssertInverseQdqGraph(const nlohmann::json& graph,
                                  const std::vector<int64_t>& shape,
                                  const QuantParamsType& input_params,
                                  const QuantParamsType& output_params) {
  ASSERT_NO_FATAL_FAILURE(AssertInverseGraph(graph, shape));
  // Inverse receives FLOAT tensors, not a quantized Inverse NodeUnit.
  // Each quantized boundary must retain its CPU-derived scale and offset.
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  EXPECT_EQ(tensors.at("X").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at("X").at("data_type"), QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("X").at("dims"), nlohmann::json(shape));
  EXPECT_EQ(tensors.at("X").at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  std::map<std::string, const nlohmann::json*> producers;
  size_t dequantizers = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == QNN_OP_DEQUANTIZE) ++dequantizers;
    for (const auto& name : node.at("output_names")) producers[name.get<std::string>()] = &node;
  }
  auto source = [&](std::string name) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto p = producers.find(name);
      if (p == producers.end() || p->second->at("type") != QNN_OP_CONVERT) break;
      name = p->second->at("input_names").at(0).get<std::string>();
    }
    return name;
  };
  size_t input_boundaries = 0;
  size_t output_boundaries = 0;
  for (const auto& node : nodes) {
    if (node.at("type") != QNN_OP_QUANTIZE) continue;
    ASSERT_EQ(node.at("input_names").size(), 1u);
    ASSERT_EQ(node.at("output_names").size(), 1u);
    const auto input_name = source(node.at("input_names").at(0).get<std::string>());
    const bool at_input = input_name == "X";
    if (at_input) {
      ++input_boundaries;
    } else {
      ++output_boundaries;
      ASSERT_NE(producers.find(input_name), producers.end());
      EXPECT_EQ(producers.at(input_name)->at("type"), QNN_OP_RESHAPE);
      const nlohmann::json& reshape = *producers.at(input_name);
      ASSERT_EQ(reshape.at("input_names").size(), 1u);
      const auto division = source(reshape.at("input_names").at(0).get<std::string>());
      ASSERT_NE(producers.find(division), producers.end());
      EXPECT_EQ(producers.at(division)->at("type"), QNN_OP_ELEMENT_WISE_DIVIDE);
    }
    const auto& expected = at_input ? input_params : output_params;
    const auto quantized_name = node.at("output_names").at(0).get<std::string>();
    const auto& tensor = tensors.at(quantized_name);
    EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_UFIXED_POINT_8);
    EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    ASSERT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_EQ(params.at("scale_offset").at("scale"), nlohmann::json(expected.scale));
    EXPECT_EQ(params.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point));
    size_t paired = 0;
    for (const auto& dq : nodes) {
      if (dq.at("type") == QNN_OP_DEQUANTIZE &&
          dq.at("input_names") == nlohmann::json::array({quantized_name})) {
        ++paired;
        ASSERT_EQ(dq.at("output_names").size(), 1u);
        const auto float_name = dq.at("output_names").at(0).get<std::string>();
        EXPECT_EQ(tensors.at(float_name).at("dims"), nlohmann::json(shape));
        const auto dtype = tensors.at(float_name).at("data_type").get<uint32_t>();
        EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
        EXPECT_EQ(tensors.at(float_name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
        size_t connected = 0;
        if (at_input) {
          for (const auto& reshape : nodes) {
            if (reshape.at("type") == QNN_OP_RESHAPE &&
                source(reshape.at("input_names").at(0).get<std::string>()) == float_name) ++connected;
          }
        } else {
          for (auto it = tensors.begin(); it != tensors.end(); ++it) {
            if (it.value().at("type") == QNN_TENSOR_TYPE_APP_READ && source(it.key()) == float_name) {
              ++connected;
              EXPECT_EQ(it.value().at("data_type"), QNN_DATATYPE_FLOAT_32);
              EXPECT_EQ(it.value().at("dims"), nlohmann::json(shape));
              EXPECT_EQ(it.value().at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
            }
          }
        }
        EXPECT_EQ(connected, 1u);
      }
    }
    EXPECT_EQ(paired, 1u);
  }
  EXPECT_EQ(input_boundaries, 1u);
  EXPECT_EQ(output_boundaries, 1u);
  EXPECT_EQ(dequantizers, 2u);
}

#if !defined(ORT_MINIMAL_BUILD) && defined(QNN_INVERSE_ENABLE_SESSION_TEST_SUPPORT)

// Accuracy and Session Snapshot share the exact ordered input draws.
inline TestInputDef<float> MakeInverseInput(const InverseSpec& spec) {
  if (!spec.data.empty()) {
    return TestInputDef<float>(spec.shape, false, spec.data);
  }
  RandomValueGenerator generator{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  return TestInputDef<float>(spec.shape, false, generator.Uniform<float>(spec.shape, spec.min, spec.max));
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

// Shared QDQ model construction preserves contrib dtype/domain and
// CPU-derived output parameters; observation adds no reference inference.
template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildQDQInverseTestCase(const std::vector<TestInputDef<float>>& input_defs,
                                                     const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                                     bool use_contrib_qdq = false,
                                                     std::vector<QuantParams<QuantType>>* observed_output_params = nullptr) {
  return [input_defs, attrs, use_contrib_qdq, observed_output_params](ModelTestBuilder& builder,
                                                                      std::vector<QuantParams<QuantType>>& output_qparams) {
    builder.graph_->set_name("qdq_inverse_graph");
    if (observed_output_params != nullptr) {
      *observed_output_params = output_qparams;
    }

    // Process input 0
    MakeTestInput(builder, "X", input_defs[0]);
    QuantParams<QuantType> input0_qparams = GetTestInputQuantParams<QuantType>(input_defs[0]);
    ::testing::Test::RecordProperty("input_data", nlohmann::json(input_defs[0].GetRawData()).dump());
    ::testing::Test::RecordProperty("input_scale", nlohmann::json(input0_qparams.scale).dump());
    ::testing::Test::RecordProperty("input_zero_point", std::to_string(input0_qparams.zero_point));
    ::testing::Test::RecordProperty("output_scale", nlohmann::json(output_qparams[0].scale).dump());
    ::testing::Test::RecordProperty("output_zero_point", std::to_string(output_qparams[0].zero_point));
    std::string input0_qdq = AddQDQNodePair<QuantType>(builder, "qdq_x", "X", input0_qparams.scale,
                                                       input0_qparams.zero_point, use_contrib_qdq);

    // Op -> Y
    std::vector<ONNX_NAMESPACE::AttributeProto> attributes = attrs;
    builder.AddNode("inverse",
                    "Inverse",
                    {input0_qdq},
                    {"Y"},
                    kMSDomain,
                    attributes);

    // Y -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder,
                                                     "qdq_out",
                                                     "Y",
                                                     output_qparams[0].scale,
                                                     output_qparams[0].zero_point,
                                                     use_contrib_qdq);
  };
}

#endif

#endif  // Full ORT session support

}  // namespace test
}  // namespace onnxruntime
