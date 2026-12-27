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

}  // namespace test
}  // namespace onnxruntime
