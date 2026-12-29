// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct MaxRoiPoolSpec {
  const char* name;
  std::vector<int64_t> input_shape;  // Original ONNX NCHW shape.
  std::vector<float> rois;
  std::vector<int64_t> pooled_shape;
  float spatial_scale;
  // Literal row-major regions: batch, hstart, hend, wstart, wend.
  // These are independent oracles, not a copy of the builder's binning algorithm.
  std::vector<std::array<int64_t, 5>> bins;
  // StridedSlice, ReduceMax, Concat, Reshape.
  std::array<size_t, 4> node_counts;
  size_t total_nodes;
  bool constant_rois = true;
};

// Preserve all seven legacy identities in source order. Runtime feature-map
// values and retiring QNN CPU numerics remain in the unchanged legacy tests.
inline const std::vector<MaxRoiPoolSpec> kMaxRoiPoolParitySpecs = {
    {"Basic", {1, 1, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f}, {2, 2}, 1.f, {{0, 0, 2, 0, 2}, {0, 0, 2, 2, 4}, {0, 2, 4, 0, 2}, {0, 2, 4, 2, 4}}, {4, 4, 1, 2}, 11},
    {"SpatialScale", {1, 1, 4, 4}, {0.f, 0.f, 0.f, 6.f, 6.f}, {2, 2}, .5f, {{0, 0, 2, 0, 2}, {0, 0, 2, 2, 4}, {0, 2, 4, 0, 2}, {0, 2, 4, 2, 4}}, {4, 4, 1, 2}, 11},
    {"NonConstantRoisRejected", {1, 1, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f}, {2, 2}, 1.f, {}, {0, 0, 0, 0}, 0, false},
    {"AdaptiveBins", {1, 2, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f}, {3, 3}, 1.f, {{0, 0, 2, 0, 2}, {0, 0, 2, 1, 3}, {0, 0, 2, 2, 4}, {0, 1, 3, 0, 2}, {0, 1, 3, 1, 3}, {0, 1, 3, 2, 4}, {0, 2, 4, 0, 2}, {0, 2, 4, 1, 3}, {0, 2, 4, 2, 4}}, {9, 9, 1, 2}, 21},
    {"EmptyBins", {1, 1, 4, 4}, {0.f, 0.f, 3.f, 1.f, 6.f}, {2, 2}, 1.f, {{0, 3, 4, 0, 1}, {0, 3, 4, 1, 2}, {0, 4, 4, 0, 1}, {0, 4, 4, 1, 2}}, {2, 2, 1, 2}, 7},
    {"MultiRoi", {1, 2, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f, 0.f, 1.f, 1.f, 3.f, 3.f, 0.f, 0.f, 0.f, 1.f, 1.f}, {2, 2}, 1.f, {{0, 0, 2, 0, 2}, {0, 0, 2, 2, 4}, {0, 2, 4, 0, 2}, {0, 2, 4, 2, 4}, {0, 1, 3, 1, 3}, {0, 1, 3, 2, 4}, {0, 2, 4, 1, 3}, {0, 2, 4, 2, 4}, {0, 0, 1, 0, 1}, {0, 0, 1, 1, 2}, {0, 1, 2, 0, 1}, {0, 1, 2, 1, 2}}, {12, 12, 4, 3}, 31},
    {"MultiImage", {2, 1, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f, 1.f, 0.f, 0.f, 3.f, 3.f}, {2, 2}, 1.f, {{0, 0, 2, 0, 2}, {0, 0, 2, 2, 4}, {0, 2, 4, 0, 2}, {0, 2, 4, 2, 4}, {1, 0, 2, 0, 2}, {1, 0, 2, 2, 4}, {1, 2, 4, 0, 2}, {1, 2, 4, 2, 4}}, {8, 8, 3, 2}, 21},
};

inline const std::vector<MaxRoiPoolSpec> kMaxRoiPoolEnhancementSpecs = {
    {"SingleBinUsesReshape", {1, 1, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f}, {1, 1}, 1.f, {{0, 0, 4, 0, 4}}, {1, 1, 0, 3}, 5},
    {"FractionalRoisRoundAwayFromZero", {1, 1, 4, 4}, {0.f, -.5f, -.5f, 2.5f, 2.5f}, {2, 2}, 1.f, {{0, 0, 2, 0, 2}, {0, 0, 2, 1, 4}, {0, 1, 4, 0, 2}, {0, 1, 4, 1, 4}}, {4, 4, 1, 2}, 11},
    {"RejectExcessiveBinCount", {1, 1, 4, 4}, {0.f, 0.f, 0.f, 3.f, 3.f}, {1, 4097}, 1.f, {}, {0, 0, 0, 0}, 0},
    {"RejectOutOfRangeBatch", {2, 1, 4, 4}, {-1.f, 0.f, 0.f, 3.f, 3.f}, {2, 2}, 1.f, {}, {0, 0, 0, 0}, 0},
};

}  // namespace test
}  // namespace onnxruntime
