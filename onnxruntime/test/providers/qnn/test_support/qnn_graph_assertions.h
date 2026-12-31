// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "QnnTypes.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

#if !defined(ORT_MINIMAL_BUILD)
#include "test/providers/qnn/qnn_test_utils.h"
#endif

namespace onnxruntime {
namespace test {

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

// Inspect the real compiled graph. Expected op types come from independent SDK
// constants in the calling op's spec; parameters come from its actual model.
inline void AssertQnnUnaryGraph(const nlohmann::json& json, const std::string& op_type,
                                const std::vector<int64_t>& shape, uint32_t dtype,
                                float input_scale, int32_t input_offset,
                                float output_scale, int32_t output_offset) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const nlohmann::json* unary = nullptr;
  size_t count = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == op_type) {
      unary = &node;
      ++count;
    }
  }
  ASSERT_EQ(count, 1u);
  ASSERT_NE(unary, nullptr);
  ASSERT_EQ(unary->at("input_names").size(), 1u);
  ASSERT_EQ(unary->at("output_names").size(), 1u);
  const auto input = unary->at("input_names")[0].get<std::string>();
  const auto output = unary->at("output_names")[0].get<std::string>();
  ASSERT_NE(input, output);
  const nlohmann::json* producer = nullptr;
  const nlohmann::json* consumer = nullptr;
  size_t producers = 0;
  size_t consumers = 0;
  for (const auto& node : nodes) {
    if (node.at("output_names").size() == 1u && node.at("output_names")[0] == input) {
      producer = &node;
      ++producers;
    }
    if (node.at("input_names").size() == 1u && node.at("input_names")[0] == output) {
      consumer = &node;
      ++consumers;
    }
  }
  ASSERT_EQ(producers, 1u);
  ASSERT_EQ(consumers, 1u);
  ASSERT_NE(producer, nullptr);
  ASSERT_NE(consumer, nullptr);
  ASSERT_EQ(producer->at("input_names").size(), 1u);
  ASSERT_EQ(consumer->at("output_names").size(), 1u);
  const auto graph_input = producer->at("input_names")[0].get<std::string>();
  const auto graph_output = consumer->at("output_names")[0].get<std::string>();
  ASSERT_NE(graph_input, graph_output);
  ASSERT_NE(graph_input, input);
  ASSERT_NE(graph_input, output);
  ASSERT_NE(graph_output, input);
  ASSERT_NE(graph_output, output);
  AssertQnnGraphNode(*producer, "Quantize", {graph_input}, {input});
  AssertQnnGraphNode(*unary, op_type, {input}, {output});
  AssertQnnGraphNode(*consumer, "Dequantize", {output}, {graph_output});
  AssertQnnGraphTensor(tensors.at(graph_input), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(graph_output), shape, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at(graph_input).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensors.at(graph_output).at("type"), QNN_TENSOR_TYPE_APP_READ);
  const auto assert_params = [&](const std::string& name, float scale, int32_t offset) {
    const auto& tensor = tensors.at(name);
    AssertQnnGraphTensor(tensor, shape, dtype);
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scale);
    EXPECT_EQ(params.at("scale_offset").at("offset").get<int32_t>(), offset);
  };
  assert_params(input, input_scale, input_offset);
  assert_params(output, output_scale, output_offset);
}

inline void AssertQnnGraphScaleOffset(const nlohmann::json& tensor, float scale, int32_t offset) {
  const auto& quant = tensor.at("quant_params");
  const auto encoding = quant.at("encoding");
  ASSERT_TRUE(encoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET || encoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET);
  const auto& params = quant.at(encoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET ? "scale_offset" : "bw_scale_offset");
  EXPECT_FLOAT_EQ(params.at("scale").get<float>(), scale);
  EXPECT_EQ(params.at("offset"), offset);
}

class ScopedQnnGraphDump {
 public:
  ~ScopedQnnGraphDump() {
    if (!temporary_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(temporary_, error);
    }
  }

  // A caller-owned diagnostic directory is retained. Only an internally
  // created temporary directory is cleaned up by this object.
  void InitializeGraphDump(std::unordered_map<std::string, std::string>& options, std::string_view temporary_prefix,
                           const std::filesystem::path& diagnostic_directory = {}) {
    if (!diagnostic_directory.empty()) {
      directory_ = diagnostic_directory;
    } else {
      const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
      directory_ = std::filesystem::temp_directory_path() / (std::string(temporary_prefix) + slot);
      ASSERT_TRUE(std::filesystem::create_directory(directory_));
      temporary_ = directory_;
    }
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
      if (!IsGraphJson(entry)) continue;
      const auto identity = ReadFileIdentity(entry.path());
      ASSERT_TRUE(identity.has_value()) << entry.path();
      before_.emplace(entry.path(), *identity);
    }
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = directory_.string();
  }

  template <typename GraphAssertion>
  void AssertCurrentGraph(GraphAssertion assert_graph) const {
    std::vector<std::filesystem::path> fresh;
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
      if (!IsGraphJson(entry)) continue;
      const auto identity = ReadFileIdentity(entry.path());
      ASSERT_TRUE(identity.has_value()) << entry.path();
      const auto previous = before_.find(entry.path());
      if (previous == before_.end() || previous->second != *identity) {
        fresh.push_back(entry.path());
      }
    }
    ASSERT_EQ(fresh.size(), 1u) << "Expected one fresh QNN graph in " << directory_;
    std::ifstream stream(fresh.front());
    ASSERT_TRUE(stream.is_open()) << fresh.front();
    const auto graph = nlohmann::json::parse(stream, nullptr, false);
    ASSERT_FALSE(graph.is_discarded()) << fresh.front();
    assert_graph(graph);
  }

 private:
  using FileIdentity = std::pair<std::filesystem::file_time_type, std::string>;

  static bool IsGraphJson(const std::filesystem::directory_entry& entry) {
    return entry.is_regular_file() && entry.path().extension() == ".json" &&
           entry.path().stem().string().find("_tensor_log") == std::string::npos;
  }

  static std::optional<FileIdentity> ReadFileIdentity(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream.is_open()) return std::nullopt;
    return FileIdentity{std::filesystem::last_write_time(path),
                        std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>())};
  }

  std::filesystem::path directory_;
  std::filesystem::path temporary_;
  // Some supported toolchains do not provide std::hash<std::filesystem::path>.
  std::map<std::filesystem::path, FileIdentity> before_;
};

inline void AssertQnnGraphScaleZeroPoint(const nlohmann::json& tensor, float scale, int32_t zero_point) {
  const auto& encoding = tensor.at("quant_params").at("scale_offset");
  EXPECT_FLOAT_EQ(encoding.at("scale").get<float>(), scale);
  EXPECT_EQ(encoding.at("offset").get<int32_t>(), -zero_point);
}

inline void AssertQnnGraphNodeByOutput(const nlohmann::json& graph, const std::string& type,
                                       const std::vector<std::string>& inputs,
                                       const std::vector<std::string>& outputs) {
  const nlohmann::json* found = nullptr;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("output_names") == nlohmann::json(outputs)) {
      ASSERT_EQ(found, nullptr) << "Duplicate output producer";
      found = &node;
    }
  }
  ASSERT_NE(found, nullptr) << "Missing " << type << " producer";
  AssertQnnGraphNode(*found, type, inputs, outputs);
}

inline void ReadQnnGraphDump(const std::filesystem::path& directory, nlohmann::json& graph) {
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      files.push_back(entry.path());
    }
  }
  ASSERT_EQ(files.size(), 1u) << "Expected one QNN graph in " << directory;
  std::ifstream stream(files[0]);
  ASSERT_TRUE(stream.good());
  graph = nlohmann::json::parse(stream);
}

#if !defined(ORT_MINIMAL_BUILD)
// A routed Accuracy run still proves the graph contract when its golden cannot be trusted.
template <typename Run, typename Check>
void RunAccuracyWithQnnGraphAssertions(ProviderOptions options, Run run, Check check) {
  const QnnScopedTempDir temp;
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = temp.path().string();
  auto& environment = QNNTestEnvironment::GetInstance();
  const auto directory = environment.dump_json() ? environment.CreateTestcaseDirs() : temp.path();
  ASSERT_NO_FATAL_FAILURE(run(options));
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFailure()) return;
  nlohmann::json graph;
  ASSERT_NO_FATAL_FAILURE(ReadQnnGraphDump(directory, graph));
  ASSERT_NO_FATAL_FAILURE(check(graph));
}
#endif

}  // namespace test
}  // namespace onnxruntime
