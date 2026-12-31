// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <functional>

#include "nlohmann/json_fwd.hpp"

namespace onnxruntime::test {

using QnnGraphJsonVerifier = std::function<void(const nlohmann::json&)>;

// Owns a fresh graph dump directory for one session. A nonempty diagnostics_dir
// retains the files in a separate child directory for that invocation.
class QnnAccuracyGraphCapture {
 public:
  explicit QnnAccuracyGraphCapture(const std::filesystem::path& diagnostics_dir);
  ~QnnAccuracyGraphCapture();

  QnnAccuracyGraphCapture(const QnnAccuracyGraphCapture&) = delete;
  QnnAccuracyGraphCapture& operator=(const QnnAccuracyGraphCapture&) = delete;

  const std::filesystem::path& Directory() const { return directory_; }
  void Verify(const QnnGraphJsonVerifier& verifier) const;

 private:
  std::filesystem::path directory_;
  bool keep_diagnostics_;
};

}  // namespace onnxruntime::test
