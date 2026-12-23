// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

struct LrnSpec {
  const char* name;
  int64_t size;
  std::vector<int64_t> shape{1, 128, 4, 5};
  float min = -10.f;
  float max = 10.f;
  float alpha = 0.0001f;
  float beta = 0.75f;
  float bias = 1.f;
};

inline const std::vector<LrnSpec> kLrnParitySpecs{
    {"LRNSize3", 3},
    {"LRNSize5", 5},
    {"LRN_size_larger_than_channel", 255},
};

inline const std::vector<LrnSpec> kLrnSessionSpecs{
    kLrnParitySpecs[0],
    kLrnParitySpecs[1],
    kLrnParitySpecs[2],
    {"NonDefaultAttributes", 3, {1, 5, 2, 3}, -2.f, 2.f, 0.03f, 0.5f, 2.f},
};

}  // namespace test
}  // namespace onnxruntime
