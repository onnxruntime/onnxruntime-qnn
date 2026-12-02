// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Golden-file path and JSON normalization helpers shared by snapshot tiers.

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime {
namespace test {

// Empty means no external golden store was provided.
inline std::string GetGoldenRootDir() {
  const char* env = std::getenv("QNN_UT_SNAPSHOT_GOLDEN_DIR");
  return (env != nullptr && env[0] != '\0') ? std::string(env) : std::string();
}

// Remove or neutralize fields that are not stable across test runs.
inline nlohmann::json& NormalizeQnnJSONGraph(nlohmann::json& graph) {
  const auto erase_tensor_ids = [](nlohmann::json& tensors) {
    if (!tensors.is_object()) return;

    for (auto& tensor : tensors.items()) {
      if (tensor.value().is_object()) {
        tensor.value().erase("id");
      }
    }
  };

  auto graph_it = graph.find("graph");
  if (graph_it != graph.end() && graph_it->is_object()) {
    auto tensors_it = graph_it->find("tensors");
    if (tensors_it != graph_it->end()) {
      erase_tensor_ids(*tensors_it);
    }

    auto nodes_it = graph_it->find("nodes");
    if (nodes_it != graph_it->end() && nodes_it->is_object()) {
      for (auto& node : nodes_it->items()) {
        if (!node.value().is_object()) continue;

        auto tensor_params_it = node.value().find("tensor_params");
        if (tensor_params_it == node.value().end() || !tensor_params_it->is_object()) continue;

        for (auto& tensor_param : tensor_params_it->items()) {
          if (tensor_param.value().is_object()) {
            erase_tensor_ids(tensor_param.value());
          }
        }
      }
    }
  }

  auto op_types_it = graph.find("op_types");
  if (op_types_it != graph.end() && op_types_it->is_array()) {
    const bool all_strings = std::all_of(op_types_it->begin(), op_types_it->end(),
                                         [](const nlohmann::json& op_type) {
                                           return op_type.is_string();
                                         });
    if (all_strings) {
      std::sort(op_types_it->begin(), op_types_it->end(),
                [](const nlohmann::json& lhs, const nlohmann::json& rhs) {
                  return lhs.get_ref<const std::string&>() < rhs.get_ref<const std::string&>();
                });
    }
  }

  return graph;
}

// Derive the golden subdirectory from a test source path, e.g.
// providers/qnn/snapshot/builder/opbuilder/clip_test.cc ->
// snapshot/builder/opbuilder/clip.
inline std::string DeriveGoldenSubdirFromFile(std::string_view file_path) {
  static constexpr std::string_view kAnchorFwd = "/providers/qnn/";
  static constexpr std::string_view kAnchorBack = "\\providers\\qnn\\";

  auto pos = file_path.rfind(kAnchorFwd);
  size_t skip = kAnchorFwd.size();
  if (pos == std::string_view::npos) {
    pos = file_path.rfind(kAnchorBack);
    skip = kAnchorBack.size();
    if (pos == std::string_view::npos) return "";
  }

  std::string rel(file_path.substr(pos + skip));

  for (std::string_view suf : {std::string_view{"_test.cc"}, std::string_view{"_test.cpp"}}) {
    if (rel.size() >= suf.size() &&
        rel.compare(rel.size() - suf.size(), suf.size(), suf) == 0) {
      rel.erase(rel.size() - suf.size());
      break;
    }
  }

  std::replace(rel.begin(), rel.end(), '\\', '/');
  return rel;
}

inline void CompareOrWriteGolden(const std::string& current,
                                 const std::string& golden_basename,
                                 const std::string& golden_subdir,
                                 const char* drift_label) {
  const std::string golden_root = GetGoldenRootDir();  // "" == golden store absent
  const bool have_root = !golden_root.empty();
  const std::string golden_dir = golden_root + "/" + golden_subdir;
  const std::string golden_path = golden_dir + "/" + golden_basename + ".json";

  const char* update_env = std::getenv("QNN_UT_SNAPSHOT_GOLDEN_UPDATE");
  const bool update = (update_env != nullptr && std::string(update_env) == "1");

  if (update) {
    ASSERT_TRUE(have_root)
        << "QNN_UT_SNAPSHOT_GOLDEN_UPDATE=1 but QNN_UT_SNAPSHOT_GOLDEN_DIR is unset — "
           "nowhere to write goldens.";
    std::filesystem::create_directories(golden_dir);
    std::ofstream out(golden_path);
    ASSERT_TRUE(out.is_open()) << "Failed to open golden file for writing: " << golden_path;
    out << current;
    out.close();
    GTEST_SKIP() << drift_label << " golden updated: " << golden_path;
    return;
  }

  // Absent golden store (or missing file) is not a failure: the gate treats it
  // as "run accuracy instead". The [QNN_GOLDEN_ABSENT] tag is an inert marker
  // here; only the CI gate parses it.
  std::ifstream in;
  if (have_root) in.open(golden_path);
  if (!have_root || !in.is_open()) {
    GTEST_SKIP() << "[QNN_GOLDEN_ABSENT] op=" << golden_subdir
                 << " name=" << golden_basename;
    return;
  }
  std::string expected((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  EXPECT_EQ(current, expected)
      << "[QNN_SNAPSHOT_DRIFT] name=" << golden_basename
      << "\n"
      << drift_label << " diff detected. Regenerate with "
                        "QNN_UT_SNAPSHOT_GOLDEN_UPDATE=1.";
}

enum class QnnSnapshotFormat { SingleGraph,
                               PartitionArray };

// Preserve the caller's golden format: existing single-partition owners store
// an object; all-partition owners store a sorted array, even for one partition.
inline void CompareQnnGraphDumps(
    std::vector<nlohmann::json> graphs,
    const std::string& golden_basename,
    const std::string& golden_subdir,
    const char* drift_label,
    QnnSnapshotFormat format = QnnSnapshotFormat::SingleGraph,
    const std::function<void(const std::vector<nlohmann::json>&)>& graph_verifier = {}) {
  ASSERT_FALSE(graphs.empty()) << "No compiled QNN graph dump was produced";
  if (format == QnnSnapshotFormat::SingleGraph) ASSERT_EQ(graphs.size(), 1u);
  for (auto& graph : graphs) NormalizeQnnJSONGraph(graph);
  if (graph_verifier) {
    graph_verifier(graphs);
    if (::testing::Test::HasFailure()) return;
  }
  std::sort(graphs.begin(), graphs.end(), [](const auto& lhs, const auto& rhs) { return lhs.dump() < rhs.dump(); });
  const auto current = format == QnnSnapshotFormat::SingleGraph ? graphs.front() : nlohmann::json(graphs);
  CompareOrWriteGolden(current.dump(2) + "\n", golden_basename, golden_subdir, drift_label);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
