// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gsl/gsl>

namespace onnxruntime {
namespace qnn {
namespace utils {

// Expand ONNX selected-axis pads into [begin_0, ..., end_0, ...] for all axes.
// The caller supplies a supported input rank. Invalid axes leave the output unchanged.
inline bool ExpandPadAxes(size_t input_rank, gsl::span<const int64_t> pads,
                          gsl::span<const int64_t> axes, std::vector<int64_t>& expanded_pads) {
  if (axes.size() > input_rank || pads.size() != axes.size() * 2) {
    return false;
  }

  const auto rank = static_cast<int64_t>(input_rank);
  std::vector<size_t> normalized_axes;
  std::vector<bool> seen(input_rank, false);
  for (int64_t axis : axes) {
    if (axis < -rank || axis >= rank) {
      return false;
    }
    const auto normalized_axis = static_cast<size_t>(axis < 0 ? axis + rank : axis);
    if (seen[normalized_axis]) {
      return false;
    }
    seen[normalized_axis] = true;
    normalized_axes.push_back(normalized_axis);
  }

  expanded_pads.assign(input_rank * 2, 0);
  for (size_t i = 0; i < normalized_axes.size(); ++i) {
    expanded_pads[normalized_axes[i]] = pads[i];
    expanded_pads[input_rank + normalized_axes[i]] = pads[axes.size() + i];
  }
  return true;
}

}  // namespace utils
}  // namespace qnn
}  // namespace onnxruntime
