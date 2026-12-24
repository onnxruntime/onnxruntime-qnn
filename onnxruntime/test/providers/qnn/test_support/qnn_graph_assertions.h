// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnTypes.h"

namespace onnxruntime {
namespace test {

inline std::map<std::filesystem::path, std::filesystem::file_time_type> GetQnnGraphDumpWriteTimes(
    const std::filesystem::path& directory) {
  std::map<std::filesystem::path, std::filesystem::file_time_type> times;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log") == std::string::npos) {
      times.emplace(entry.path(), entry.last_write_time());
    }
  }
  return times;
}

// The optional timestamps exclude unchanged dumps in a diagnostic directory
// retained from an earlier run. Fresh owned directories need no baseline.
inline void AssertQnnGraphDump(
    const std::filesystem::path& directory, nlohmann::json& graph,
    const std::map<std::filesystem::path, std::filesystem::file_time_type>& previous_write_times = {}) {
  ASSERT_TRUE(std::filesystem::is_directory(directory)) << directory;
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log") == std::string::npos) {
      const auto previous = previous_write_times.find(entry.path());
      if (previous != previous_write_times.end() && entry.last_write_time() == previous->second) {
        continue;
      }
      dumps.push_back(entry.path());
    }
  }
  ASSERT_EQ(dumps.size(), 1u) << "Expected one current QNN graph dump in " << directory;
  std::ifstream stream(dumps.front());
  ASSERT_TRUE(stream.is_open()) << dumps.front();
  graph = nlohmann::json::parse(stream, nullptr, /*allow_exceptions=*/false);
  ASSERT_FALSE(graph.is_discarded()) << "Invalid QNN graph JSON: " << dumps.front();
}

inline void AssertQnnGraphNode(const nlohmann::json& node, const std::string& type,
                               const std::vector<std::string>& input_names,
                               const std::vector<std::string>& output_names) {
  EXPECT_EQ(node.at("type"), type);
  EXPECT_EQ(node.at("input_names"), nlohmann::json(input_names));
  EXPECT_EQ(node.at("output_names"), nlohmann::json(output_names));
}

inline void AssertQnnGraphTensor(const nlohmann::json& tensor,
                                 const std::vector<int64_t>& shape, uint32_t dtype) {
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  EXPECT_EQ(tensor.at("data_type"), dtype);
}

inline void AssertQnnGraphQuantParamsEqual(const nlohmann::json& lhs, const nlohmann::json& rhs) {
  EXPECT_EQ(lhs.at("quant_params"), rhs.at("quant_params"));
}

inline void AssertQnnGraphQuantParams(const nlohmann::json& tensor, float scale, int32_t offset) {
  const auto& params = tensor.at("quant_params");
  ASSERT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
  ASSERT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(params.at("scale_offset").at("offset"), offset);
}

// Follow only framework quantization/conversion edges to the actual model IO.
// Operator-specific arithmetic and Cast chains must be asserted by their owner.
inline void AssertQnnGraphBoundary(const nlohmann::json& json, std::string name, bool is_input,
                                   const std::vector<int64_t>& shape, uint32_t boundary_dtype) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto boundary_type = is_input ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ;
  for (size_t step = 0; step <= nodes.size(); ++step) {
    ASSERT_TRUE(tensors.contains(name)) << name;
    const auto& tensor = tensors.at(name);
    if (tensor.at("type") == boundary_type) {
      AssertQnnGraphTensor(tensor, shape, boundary_dtype);
      return;
    }
    const nlohmann::json* edge = nullptr;
    for (const auto& node : nodes) {
      const auto& connections = node.at(is_input ? "output_names" : "input_names");
      for (const auto& connection : connections) {
        if (connection == name) {
          ASSERT_EQ(edge, nullptr) << "Ambiguous boundary connection: " << name;
          edge = &node;
        }
      }
    }
    ASSERT_NE(edge, nullptr) << "Disconnected model boundary: " << name;
    const auto type = edge->at("type").get<std::string>();
    ASSERT_TRUE(type == "Quantize" || type == "Dequantize" || type == "Convert") << type;
    ASSERT_EQ(edge->at("input_names").size(), 1u);
    ASSERT_EQ(edge->at("output_names").size(), 1u);
    const auto input_name = edge->at("input_names")[0].get<std::string>();
    const auto output_name = edge->at("output_names")[0].get<std::string>();
    ASSERT_NE(input_name, output_name);
    ASSERT_TRUE(tensors.contains(input_name));
    ASSERT_TRUE(tensors.contains(output_name));
    EXPECT_EQ(tensors.at(input_name).at("dims"), nlohmann::json(shape));
    EXPECT_EQ(tensors.at(output_name).at("dims"), nlohmann::json(shape));
    const auto input_dtype = tensors.at(input_name).at("data_type").get<uint32_t>();
    const auto output_dtype = tensors.at(output_name).at("data_type").get<uint32_t>();
    const auto is_float = [](uint32_t dtype) { return dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16; };
    const auto is_quantized = [](uint32_t dtype) { return dtype == QNN_DATATYPE_UFIXED_POINT_8 || dtype == QNN_DATATYPE_UFIXED_POINT_16; };
    if (type == "Convert") {
      EXPECT_TRUE(is_float(input_dtype));
      EXPECT_TRUE(is_float(output_dtype));
      EXPECT_EQ(tensors.at(input_name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
      EXPECT_EQ(tensors.at(output_name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    } else {
      EXPECT_TRUE(type == "Quantize" ? is_float(input_dtype) && is_quantized(output_dtype)
                                     : is_quantized(input_dtype) && is_float(output_dtype));
    }
    name = is_input ? input_name : output_name;
  }
  FAIL() << "Boundary conversion cycle";
}

inline void AssertVariadicAddGraph(const nlohmann::json& json,
                                   const std::vector<std::vector<int64_t>>& input_shapes,
                                   const std::vector<int64_t>& output_shape, uint32_t dtype,
                                   std::vector<std::string>& input_names, std::string& output_name) {
  const auto& graph = json.at("graph");
  std::vector<const nlohmann::json*> adds;
  std::set<std::string> add_outputs;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == "ElementWiseAdd") {
      ASSERT_EQ(node.at("input_names").size(), 2u);
      ASSERT_EQ(node.at("output_names").size(), 1u);
      adds.push_back(&node);
      EXPECT_TRUE(add_outputs.insert(node.at("output_names")[0].get<std::string>()).second);
    }
  }
  ASSERT_GE(input_shapes.size(), 2u);
  ASSERT_EQ(adds.size(), input_shapes.size() - 1);
  input_names.clear();
  output_name.clear();
  for (size_t index = 0; index + 1 < input_shapes.size(); ++index) {
    const auto found = std::find_if(adds.begin(), adds.end(), [&](const auto* node) {
      const auto first = node->at("input_names")[0].template get<std::string>();
      const auto second = node->at("input_names")[1].template get<std::string>();
      return index == 0 ? !add_outputs.count(first) && !add_outputs.count(second) : first == output_name;
    });
    ASSERT_NE(found, adds.end()) << "Disconnected variadic Add chain";
    const auto& node = **found;
    if (index == 0) input_names.push_back(node.at("input_names")[0].get<std::string>());
    input_names.push_back(node.at("input_names")[1].get<std::string>());
    output_name = node.at("output_names")[0].get<std::string>();
    AssertQnnGraphTensor(graph.at("tensors").at(output_name), output_shape, dtype);
    if (dtype == QNN_DATATYPE_FLOAT_32) {
      EXPECT_EQ(graph.at("tensors").at(output_name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    }
    adds.erase(found);
  }
  EXPECT_EQ(std::set<std::string>(input_names.begin(), input_names.end()).size(), input_shapes.size());
  for (size_t index = 0; index < input_names.size(); ++index) {
    AssertQnnGraphTensor(graph.at("tensors").at(input_names[index]), input_shapes[index], dtype);
  }
}

inline void AssertQnnGraphQuantizedInput(const nlohmann::json& json, std::string name,
                                         const std::vector<int64_t>& shape, uint32_t dtype,
                                         float scale, int32_t offset) {
  const auto& graph = json.at("graph");
  for (size_t step = 0; step <= graph.at("nodes").size(); ++step) {
    const nlohmann::json* producer = nullptr;
    for (const auto& node : graph.at("nodes")) {
      if (node.at("output_names") == nlohmann::json(std::vector<std::string>{name})) {
        ASSERT_EQ(producer, nullptr);
        producer = &node;
      }
    }
    ASSERT_NE(producer, nullptr) << name;
    ASSERT_EQ(producer->at("input_names").size(), 1u);
    name = producer->at("input_names")[0].get<std::string>();
    if (producer->at("type") == "Dequantize") {
      const auto& tensor = graph.at("tensors").at(name);
      AssertQnnGraphTensor(tensor, shape, dtype);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(tensor, scale, offset));
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, name, true, shape, QNN_DATATYPE_FLOAT_32));
      return;
    }
    ASSERT_EQ(producer->at("type"), "Convert");
  }
  FAIL() << "Quantized input conversion cycle";
}

inline void AssertQnnGraphQuantizedOutput(const nlohmann::json& json, std::string name,
                                          const std::vector<int64_t>& shape, uint32_t dtype,
                                          float scale, int32_t offset) {
  const auto& graph = json.at("graph");
  for (size_t step = 0; step <= graph.at("nodes").size(); ++step) {
    const nlohmann::json* consumer = nullptr;
    for (const auto& node : graph.at("nodes")) {
      if (node.at("input_names") == nlohmann::json(std::vector<std::string>{name})) {
        ASSERT_EQ(consumer, nullptr);
        consumer = &node;
      }
    }
    ASSERT_NE(consumer, nullptr) << name;
    ASSERT_EQ(consumer->at("output_names").size(), 1u);
    name = consumer->at("output_names")[0].get<std::string>();
    if (consumer->at("type") == "Quantize") {
      const auto& tensor = graph.at("tensors").at(name);
      AssertQnnGraphTensor(tensor, shape, dtype);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(tensor, scale, offset));
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, name, false, shape, QNN_DATATYPE_FLOAT_32));
      return;
    }
    ASSERT_EQ(consumer->at("type"), "Convert");
  }
  FAIL() << "Quantized output conversion cycle";
}

}  // namespace test
}  // namespace onnxruntime
