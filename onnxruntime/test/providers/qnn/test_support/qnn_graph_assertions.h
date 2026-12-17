// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

inline void AssertQnnGraphScaleOffset(const nlohmann::json& tensor, float scale, int32_t zero_point) {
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
    if (entry.path().extension() == ".json" &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      files.push_back(entry.path());
    }
  }
  ASSERT_EQ(files.size(), 1u) << "Expected one QNN graph in " << directory;
  std::ifstream stream(files[0]);
  ASSERT_TRUE(stream.good());
  graph = nlohmann::json::parse(stream);
}

}  // namespace test
}  // namespace onnxruntime
