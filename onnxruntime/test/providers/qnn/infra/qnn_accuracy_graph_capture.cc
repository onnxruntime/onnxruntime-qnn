// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "qnn_accuracy_graph_capture.h"

#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime::test {

QnnAccuracyGraphCapture::QnnAccuracyGraphCapture(const std::filesystem::path& diagnostics_dir)
    : keep_diagnostics_(!diagnostics_dir.empty()) {
  const auto root = keep_diagnostics_ ? diagnostics_dir : std::filesystem::temp_directory_path();
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto prefix = "qnn_accuracy_graph_" + std::to_string(stamp) + "_";
  for (size_t i = 0; i < 100; ++i) {
    auto directory = root / (prefix + std::to_string(i));
    // Only use the directory if this invocation created it. Another process
    // may already own this name, even if the clock value is the same.
    if (std::filesystem::create_directory(directory)) {
      directory_ = std::move(directory);
      return;
    }
  }
  throw std::runtime_error("Could not create a private QNN Accuracy graph directory under " + root.string());
}

QnnAccuracyGraphCapture::~QnnAccuracyGraphCapture() {
  if (!keep_diagnostics_) {
    std::error_code ignored;
    std::filesystem::remove_all(directory_, ignored);
  }
}

void QnnAccuracyGraphCapture::Verify(const QnnGraphJsonVerifier& verifier) const {
  std::filesystem::path graph_path;
  for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
    const auto& path = entry.path();
    if (!entry.is_regular_file() || path.extension() != ".json") {
      continue;
    }
    constexpr std::string_view kTensorLogSuffix = "_tensor_log.json";
    const auto filename = path.filename().string();
    if (filename.size() >= kTensorLogSuffix.size() &&
        filename.compare(filename.size() - kTensorLogSuffix.size(), kTensorLogSuffix.size(), kTensorLogSuffix) == 0) {
      continue;
    }
    ASSERT_TRUE(graph_path.empty()) << "Found multiple QNN graph dumps in " << directory_;
    graph_path = path;
  }
  ASSERT_FALSE(graph_path.empty()) << "No QNN graph dump in " << directory_;
  std::ifstream stream(graph_path);
  ASSERT_TRUE(stream.is_open()) << graph_path;
  const auto graph = nlohmann::json::parse(stream, nullptr, false);
  ASSERT_TRUE(graph.contains("graph") && graph.at("graph").is_object()) << "Invalid QNN graph JSON in " << graph_path;
  SCOPED_TRACE(graph_path.string());
  verifier(graph);
}

}  // namespace onnxruntime::test
