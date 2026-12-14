// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

// Names retain legacy case identity. CPU-only runtime behavior is excluded;
// its distinct batch shapes have common Snapshot and HTP Accuracy owners.
struct InverseSpec {
  const char* name;
  std::vector<int64_t> shape;
  bool qdq;
  float min;
  float max;
  std::vector<float> data{};
  std::vector<float> expected{};
};

inline const std::vector<InverseSpec> kInverseCpuShapeSpecs = {
    {"Inverse_2d_test", {2, 2}, false, -100.f, 100.f},
    {"Inverse_3d_test", {5, 2, 2}, false, -100.f, 100.f},
    {"Inverse_4d_test", {1, 5, 2, 2}, false, -100.f, 100.f}};

inline const std::vector<InverseSpec> kInverseFp32Specs = {
    {"Inverse_2d", {2, 2}, false, -100.f, 100.f},
    {"Inverse_3d", {10, 2, 2}, false, -100.f, 100.f},
    {"Inverse_4d", {1, 10, 2, 2}, false, -100.f, 100.f}};

inline const std::vector<InverseSpec> kInverseQdqSpecs = {
    {"Inverse_qdq_2d", {2, 2}, true, -10.f, 10.f},
    {"Inverse_qdq_3d", {10, 2, 2}, true, -10.f, 10.f},
    {"Inverse_qdq_4d", {1, 10, 2, 2}, true, -10.f, 10.f}};

// Literal data isolates determinant sign and independence across batches.
inline const std::vector<InverseSpec> kInverseEnhancementSpecs = {
    {"MixedDeterminantsIndependentBatches", {2, 2, 2}, false, 0.f, 0.f, {1.f, 2.f, 3.f, 4.f, 4.f, 1.f, 2.f, 3.f}, {-2.f, 1.f, 1.5f, -0.5f, 0.3f, -0.1f, -0.2f, 0.4f}}};

}  // namespace test
}  // namespace onnxruntime
