// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace onnxruntime {
namespace qnn {
namespace utils {

struct SingletonDimensionCompactionPlan {
  std::vector<uint32_t> original_shape;
  std::vector<uint32_t> compact_shape;
  std::vector<size_t> removed_axes;
};

// Remove singleton axes without changing element order.
// Callers must verify operator semantics and backend support.
inline std::optional<SingletonDimensionCompactionPlan> GetSingletonDimensionCompactionPlan(
    const std::vector<uint32_t>& shape) {
  if (shape.empty()) {
    return std::nullopt;
  }

  SingletonDimensionCompactionPlan plan{shape, {}, {}};
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    const uint32_t dimension = shape[axis];
    if (dimension == 0) {
      return std::nullopt;
    }
    if (dimension == 1) {
      plan.removed_axes.push_back(axis);
    } else {
      plan.compact_shape.push_back(dimension);
    }
  }

  // Keep one original axis for an all-singleton tensor instead of creating a scalar.
  if (plan.compact_shape.empty()) {
    plan.compact_shape.push_back(1);
    plan.removed_axes.erase(plan.removed_axes.begin());
  }
  if (plan.removed_axes.empty()) {
    return std::nullopt;
  }
  return plan;
}

// Pointwise unary operators preserve element order when adjacent axes merge.
// Remove singleton axes, then merge leading dimensions into a rank-3 view.
inline std::optional<std::vector<uint32_t>> GetPointwiseUnaryPhysicalShape(
    const std::vector<uint32_t>& shape) {
  const auto singleton_plan = GetSingletonDimensionCompactionPlan(shape);
  if (!singleton_plan) {
    return std::nullopt;
  }
  std::vector<uint32_t> physical_shape = singleton_plan->compact_shape;
  while (physical_shape.size() > 3) {
    const uint64_t merged_dimension = static_cast<uint64_t>(physical_shape[0]) * physical_shape[1];
    if (merged_dimension > std::numeric_limits<uint32_t>::max()) {
      return std::nullopt;
    }
    physical_shape[0] = static_cast<uint32_t>(merged_dimension);
    physical_shape.erase(physical_shape.begin() + 1);
  }
  return physical_shape;
}

}  // namespace utils
}  // namespace qnn
}  // namespace onnxruntime
