// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace onnxruntime {
namespace test {

// Snapshot and Accuracy use the same stable name and graph/input specification.
// And-7 (used by opset 17) accepts bool tensors with multidirectional broadcasting.
struct AndSpec {
  const char* name;
  std::vector<int64_t> lhs_shape;
  std::vector<bool> lhs_data;
  std::vector<int64_t> rhs_shape;
  std::vector<bool> rhs_data;
  bool rhs_initializer;
  std::vector<int64_t> output_shape;
  int opset;
};

inline const std::vector<AndSpec> kAndSpecs = {
    // Exact BinaryOp_And4D setup: the historical name actually describes rank 2.
    {"And_Bool_Rank2_TruthTable",
     {1, 4},
     {false, false, true, true},
     {1, 4},
     {false, true, false, true},
     false,
     {1, 4},
     17},
    // Both operands broadcast: neither operand alone has the output shape.
    {"And_Bool_Rank4_MultidirectionalBroadcast",
     {1, 2, 1, 4},
     {false, false, true, true, true, true, false, false},
     {1, 1, 2, 1},
     {false, true},
     false,
     {1, 2, 2, 4},
     17},
    {"And_Bool_Rank2_StaticRhs",
     {1, 4},
     {false, false, true, true},
     {1, 4},
     {false, true, false, true},
     true,
     {1, 4},
     17},
};

}  // namespace test
}  // namespace onnxruntime
