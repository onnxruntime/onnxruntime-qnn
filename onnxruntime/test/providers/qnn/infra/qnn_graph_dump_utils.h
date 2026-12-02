// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime {
namespace test {

// Claim an exclusive slot. Never delete a directory belonging to another run,
// including a concurrent invocation of the same legacy/focused scenario.
class QnnGraphDumpDirectory {
 public:
  explicit QnnGraphDumpDirectory(std::string prefix = "qnn_graph") {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    if (info != nullptr) prefix += "_" + std::string(info->test_suite_name()) + "_" + info->name();
    for (char& c : prefix) {
      if (std::string("/\\:*?\"<>|").find(c) != std::string::npos) c = '_';
    }
    static std::atomic<uint64_t> sequence{0};
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 100; ++attempt) {
      auto candidate = root / (prefix + "_" + std::to_string(timestamp) + "_" + std::to_string(sequence.fetch_add(1)));
      std::error_code error;
      if (std::filesystem::create_directory(candidate, error)) {
        path_ = std::move(candidate);
        return;
      }
      if (error && error != std::errc::file_exists) {
        throw std::runtime_error("Could not create QNN dump directory: " + error.message());
      }
    }
    throw std::runtime_error("Could not claim an exclusive QNN dump directory");
  }

  ~QnnGraphDumpDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  QnnGraphDumpDirectory(const QnnGraphDumpDirectory&) = delete;
  QnnGraphDumpDirectory& operator=(const QnnGraphDumpDirectory&) = delete;
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

inline std::vector<nlohmann::json> ReadQnnGraphDumps(const std::filesystem::path& directory) {
  std::vector<nlohmann::json> graphs;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".json" ||
        entry.path().stem().string().find("_tensor_log") != std::string::npos) continue;
    std::ifstream stream(entry.path());
    if (!stream.is_open()) throw std::runtime_error("Could not read QNN graph dump: " + entry.path().string());
    auto graph = nlohmann::json::parse(stream);
    if (!graph.contains("graph") || !graph.at("graph").contains("nodes")) {
      throw std::runtime_error("Missing graph/nodes in QNN graph dump: " + entry.path().string());
    }
    graphs.push_back(std::move(graph));
  }
  return graphs;
}

}  // namespace test
}  // namespace onnxruntime
