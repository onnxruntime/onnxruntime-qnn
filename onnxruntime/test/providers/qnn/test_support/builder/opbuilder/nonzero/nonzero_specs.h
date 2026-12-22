// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

enum class NonZeroInputKind { Float,
                              Bool,
                              QdqU8,
                              QdqU16 };

struct NonZeroSpec {
  const char* name;
  NonZeroInputKind kind;
  std::vector<int64_t> input_shape;
  std::vector<float> float_data;
  std::vector<bool> bool_data;
  int opset;
  int64_t nonzero_count;
};

}  // namespace test
}  // namespace onnxruntime
