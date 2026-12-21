// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <vector>

namespace onnxruntime {
namespace test {

struct SimpleSumSpec {
  const char* name;
  size_t input_count;
  bool broadcast;
  bool uint16;
  int opset;
};

// Preserve each legacy input-generation, dtype/domain and opset variant.
inline const std::vector<SimpleSumSpec> kSimpleSumSpecs = {
    {"VariadicOp_Sum_3Inputs_BroadcastMixedRank_U8", 3, true, false, 13},
    {"VariadicOp_Sum_2Inputs", 2, false, false, 17},
    {"VariadicOp_Sum_3Inputs", 3, false, false, 17},
    {"VariadicOp_Sum_3Inputs_U16", 3, false, true, 17},
};

struct SimpleSumFoldSpec {
  const char* name;
  const char* op;
  size_t input_count;
  bool broadcast;
  bool int64;
};

// Common lowering exposed by legacy CPU cases, without CPU numerical parity.
inline const std::vector<SimpleSumFoldSpec> kSimpleSumFoldSpecs = {
    {"VariadicOp_Sum_3Inputs", "Sum", 3, false, false},
    {"VariadicOp_Sum_2Inputs", "Sum", 2, false, false},
    {"VariadicOp_Sum_3Inputs_BroadcastMixedRank", "Sum", 3, true, false},
};

}  // namespace test
}  // namespace onnxruntime
