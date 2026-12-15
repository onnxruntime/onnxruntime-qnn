// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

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
  bool dynamic_output = false;
};

inline int64_t NonZeroCapacity(const NonZeroSpec& spec) {
  return std::accumulate(spec.input_shape.begin(), spec.input_shape.end(), int64_t{1}, std::multiplies<>{});
}

inline ProviderOptions NonZeroHtpProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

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

inline const NonZeroSpec& GetNonZeroDynamicOutputSpec() {
  static const NonZeroSpec spec{
      "NonZero_DynamicOutputShape_Negative", NonZeroInputKind::Float, {2, 3}, {1, 0, 3, 0, 5, 0}, {}, 11, 3, true};
  return spec;
}

inline void BuildNonZeroModel(ModelTestBuilder& builder, const NonZeroSpec& spec) {
  if (spec.kind == NonZeroInputKind::Bool) {
    MakeTestInput<bool>(builder, "X", TestInputDef<bool>(spec.input_shape, false, spec.bool_data));
  } else {
    MakeTestInput<float>(builder, "X", TestInputDef<float>(spec.input_shape, false, spec.float_data));
  }
  std::string input = "X";
  if (spec.kind == NonZeroInputKind::QdqU8) {
    input = AddQDQNodePair<uint8_t>(builder, "qdq_in", "X", 0.02f, uint8_t{0});
  } else if (spec.kind == NonZeroInputKind::QdqU16) {
    input = AddQDQNodePair<uint16_t>(builder, "qdq_in", "X", 0.02f, uint16_t{0});
  }
  builder.AddNode("nonzero_node", "NonZero", {input}, {"Y"}, kOnnxDomain);
  builder.MakeOutput<int64_t>("Y", std::vector<int64_t>{static_cast<int64_t>(spec.input_shape.size()),
                                                        spec.dynamic_output ? int64_t{-1} : NonZeroCapacity(spec)});
}

inline GetTestModelFn BuildNonZeroModelFn(const NonZeroSpec& spec) {
  return [spec](ModelTestBuilder& builder) { BuildNonZeroModel(builder, spec); };
}

}  // namespace test
}  // namespace onnxruntime
