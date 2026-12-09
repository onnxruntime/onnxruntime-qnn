// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

// Names retain legacy case identity. CPU-only runtime behavior is excluded;
// its distinct batch shapes still have a common op-builder Snapshot owner.
struct InverseSpec {
  const char* name;
  std::vector<int64_t> shape;
  bool qdq;
  float min;
  float max;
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

}  // namespace test
}  // namespace onnxruntime
