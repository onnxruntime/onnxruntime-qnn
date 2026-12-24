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

// Exact executable literals/opsets from nonzero_test.cc, in source order.
// QDQ scale is fixed by legacy setup; it is not derived from the input range.
inline const std::vector<NonZeroSpec>& GetNonZeroParitySpecs() {
  static const std::vector<NonZeroSpec> specs{
      {"NonZero_1D_Float", NonZeroInputKind::Float, {5}, {0, 1, 0, 2, 0}, {}, 11, 2},
      {"NonZero_2D_Float", NonZeroInputKind::Float, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 11, 3},
      {"NonZero_2D_QDQ_Uint8", NonZeroInputKind::QdqU8, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 11, 3},
      {"NonZero_2D_QDQ_Uint16", NonZeroInputKind::QdqU16, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 21, 3},
      {"NonZero_2D_Bool", NonZeroInputKind::Bool, {2, 3}, {}, {true, false, true, false, true, false}, 11, 3},
      {"NonZero_3D_Bool", NonZeroInputKind::Bool, {2, 2, 3}, {}, {true, false, true, false, true, false, true, true, false, false, false, true}, 11, 6},
      {"NonZero_3D_Bool_All_False", NonZeroInputKind::Bool, {2, 2, 3}, {}, {false, false, false, false, false, false, false, false, false, false, false, false}, 11, 0},
      {"NonZero_AllNonZero", NonZeroInputKind::Float, {2, 2}, {1, 2, 3, 4}, {}, 11, 4},
      {"NonZero_AllZero", NonZeroInputKind::Float, {2, 2}, {0, 0, 0, 0}, {}, 11, 0},
  };
  return specs;
}

inline const NonZeroSpec& GetNonZeroSignedZeroSpec() {
  static const NonZeroSpec spec{
      "NonZero_NegativeAndSignedZero", NonZeroInputKind::Float, {5}, {-1.0f, -0.0f, 2.0f, 0.0f, 3.0f}, {}, 11, 3};
  return spec;
}
inline const NonZeroSpec& GetNonZeroGatherSpec() {
  static const NonZeroSpec spec{
      "NonZero_Gather_1D_Int32", NonZeroInputKind::Float, {5}, {1, 2, 3, 4, 5}, {}, 13, 5};
  return spec;
}

}  // namespace test
}  // namespace onnxruntime
