// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

// Declared shapes at the builder boundary, after ONNX shape inference.
struct UpsampleSpec {
  const char* name;
  int opset;
  const char* mode;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<float> scales;
  const char* expected_qnn_type;
};

inline const std::vector<UpsampleSpec> kUpsampleParitySpecs = {
    {"Nearest4D_Opset9", 9, "nearest", {1, 3, 4, 4}, {1, 3, 6, 6}, {1, 1, 1.5f, 1.5f}, "ResizeNearestNeighbor"},
    {"Linear4D_Opset9", 9, "linear", {1, 3, 4, 4}, {1, 3, 6, 6}, {1, 1, 1.5f, 1.5f}, "ResizeBilinear"},
    {"Nearest4D_Opset7", 7, "nearest", {1, 3, 4, 4}, {1, 3, 6, 6}, {1, 1, 1.5f, 1.5f}, "ResizeNearestNeighbor"},
    {"Linear4D_Opset7", 7, "linear", {1, 3, 4, 4}, {1, 3, 6, 6}, {1, 1, 1.5f, 1.5f}, "ResizeBilinear"},
    {"Nearest5D", 9, "nearest", {1, 3, 4, 4, 4}, {1, 3, 6, 6, 6}, {1, 1, 1.5f, 1.5f, 1.5f}, "Resize"},
};

inline const std::vector<UpsampleSpec> kUpsampleEnhancementSpecs = {
    {"DefaultNearest4D", 9, nullptr, {1, 3, 4, 4}, {1, 3, 6, 6}, {1, 1, 1.5f, 1.5f}, "ResizeNearestNeighbor"},
    {"Linear3D", 9, "linear", {1, 3, 4}, {1, 3, 6}, {1, 1, 1.5f}, "Resize"},
};

}  // namespace test
}  // namespace onnxruntime
