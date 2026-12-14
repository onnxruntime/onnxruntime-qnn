// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime {
namespace test {

// Read the graph emitted by session compilation, excluding per-tensor logs.
// Missing or ambiguous partitions fail even when a numerical check passes.
inline void ReadSingleQnnGraphDump(const std::filesystem::path& directory,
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

}  // namespace test
}  // namespace onnxruntime
