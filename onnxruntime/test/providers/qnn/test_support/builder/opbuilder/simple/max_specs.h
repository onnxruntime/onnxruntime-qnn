// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <vector>

namespace onnxruntime {
namespace test {

struct SimpleMaxFoldSpec {
  const char* name;
  const char* op;
  size_t input_count;
  bool broadcast;
  bool int64;
};

// Common lowering exposed by legacy CPU cases, without CPU numerical parity.
inline const std::vector<SimpleMaxFoldSpec> kSimpleMaxFoldSpecs = {
    {"VariadicOp_Max_3Inputs_Int64Output", "Max", 3, false, true},
};

}  // namespace test
}  // namespace onnxruntime
