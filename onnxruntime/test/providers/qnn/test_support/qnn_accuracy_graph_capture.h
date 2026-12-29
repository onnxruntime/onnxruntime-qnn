// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

class QnnAccuracyGraphCapture {
 public:
  QnnAccuracyGraphCapture() {
    auto& env = QNNTestEnvironment::GetInstance();
    if (env.dump_json()) {
      // Match the shared runners' diagnostic path without staging or cleaning it.
      directory_ = env.CreateTestcaseDirs();
      previous_write_times_ = GetQnnGraphDumpWriteTimes(directory_);
    } else {
      directory_ = CreateTemporaryDirectory();
      owns_directory_ = true;
    }
  }

  QnnAccuracyGraphCapture(const QnnAccuracyGraphCapture&) = delete;
  QnnAccuracyGraphCapture& operator=(const QnnAccuracyGraphCapture&) = delete;

  ~QnnAccuracyGraphCapture() {
    if (owns_directory_) {
      std::error_code ec;
      std::filesystem::remove_all(directory_, ec);
    }
  }

  void Configure(ProviderOptions& options) const {
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = directory_.string();
  }

  void AssertGraphDump(nlohmann::json& graph) const {
    AssertQnnGraphDump(directory_, graph, previous_write_times_);
  }

 private:
  static std::filesystem::path CreateTemporaryDirectory() {
    const auto prefix = std::filesystem::temp_directory_path() /
                        ("qnn-accuracy-graph-" +
                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    // Only a directory created by this invocation belongs to its cleanup.
    for (int attempt = 0; attempt < 128; ++attempt) {
      auto candidate = prefix;
      candidate += "-" + std::to_string(attempt);
      if (std::filesystem::create_directory(candidate)) {
        return candidate;
      }
    }
    throw std::runtime_error("Failed to allocate a unique QNN Accuracy graph directory");
  }

  std::filesystem::path directory_;
  std::map<std::filesystem::path, std::filesystem::file_time_type> previous_write_times_;
  bool owns_directory_ = false;
};

}  // namespace onnxruntime::test
