// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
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

struct SimpleFoldSpec {
  const char* name;
  const char* op;
  size_t input_count;
  bool broadcast;
  bool int64;
};

// These preserve common lowering contracts exposed by CPU legacy cases;
// they do not claim retiring CPU-backend runtime parity.
inline const std::vector<SimpleFoldSpec> kSimpleFoldSpecs = {
    {"VariadicOp_Sum_3Inputs", "Sum", 3, false, false},
    {"VariadicOp_Sum_2Inputs", "Sum", 2, false, false},
    {"VariadicOp_Sum_3Inputs_BroadcastMixedRank", "Sum", 3, true, false},
    {"VariadicOp_Max_3Inputs_Int64Output", "Max", 3, false, true},
    {"VariadicOp_Min_3Inputs_Int64Output", "Min", 3, false, true},
};

}  // namespace test
}  // namespace onnxruntime
