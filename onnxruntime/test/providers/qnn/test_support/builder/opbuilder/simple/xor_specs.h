// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct XorSpec {
  const char* name;
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<bool>> input_data;
  std::vector<int64_t> output_shape;
  int opset;
};

inline const std::vector<XorSpec> kXorSpecs = {
    {"TruthTable_Bool", {{1, 4}, {1, 4}}, {{false, false, true, true}, {false, true, false, true}}, {1, 4}, 17},
    {"Broadcast_Bool", {{2, 1, 4}, {2, 3, 4}}, {{true, false, true, false, true, false, true, false}, {true, false, false, true, false, false, true, false, false, true, false, false, true, false, false, true, false, false, true, false, false, true, false, false}}, {2, 3, 4}, 17},
};

}  // namespace onnxruntime::test
