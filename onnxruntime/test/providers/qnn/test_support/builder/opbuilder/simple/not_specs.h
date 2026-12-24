// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime::test {

struct NotSpec {
  const char* name;
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<bool>> input_data;
  std::vector<int64_t> output_shape;
  int opset;
};

inline const std::vector<NotSpec> kNotSpecs = {
    {"TruthTable_Bool", {{1, 4}}, {{false, false, true, true}}, {1, 4}, 17},
};

}  // namespace onnxruntime::test
