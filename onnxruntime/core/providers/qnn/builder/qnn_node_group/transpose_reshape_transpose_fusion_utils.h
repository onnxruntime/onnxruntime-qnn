// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace onnxruntime {
namespace qnn {
namespace utils {

// Resolve the permutation used by Transpose fusion before the matcher indexes it.
// Axis values must already be validated by ONNX shape inference.
inline std::optional<std::vector<int64_t>> GetTransposePerm(
    std::optional<std::vector<int64_t>> perm, size_t input_rank, size_t output_rank) {
  if (input_rank != output_rank) {
    return std::nullopt;
  }

  // Shape inference computes this default without adding a perm attribute to the node.
  if (!perm.has_value()) {
    std::vector<int64_t> default_perm(input_rank);
    for (size_t i = 0; i < input_rank; ++i) {
      default_perm[i] = static_cast<int64_t>(input_rank - 1 - i);
    }
    return default_perm;
  }

  // A short or explicitly empty permutation must not be interpreted as the default.
  if (perm->size() != input_rank) {
    return std::nullopt;
  }

  return perm;
}

}  // namespace utils
}  // namespace qnn
}  // namespace onnxruntime
