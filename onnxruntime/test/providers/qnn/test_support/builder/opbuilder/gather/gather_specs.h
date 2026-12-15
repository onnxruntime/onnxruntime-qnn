// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_specs.h"

namespace onnxruntime {
namespace test {

inline const NonZeroSpec& GetNonZeroGatherSpec() {
  static const NonZeroSpec spec{
      "NonZero_Gather_1D_Int32", NonZeroInputKind::Float, {5}, {1, 2, 3, 4, 5}, {}, 13, 5};
  return spec;
}

// Gather's shared-index scenario preserves the complete legacy graph. NonZero has one immediate Reshape
// consumer; the later Cast's int32 indices fan out to two Gather nodes.
inline void BuildNonZeroGatherModel(ModelTestBuilder& builder) {
  const auto& spec = GetNonZeroGatherSpec();
  MakeTestInput<float>(builder, "mask", TestInputDef<float>(spec.input_shape, false, spec.float_data));
  builder.AddNode("nonzero_node", "NonZero", {"mask"}, {"nonzero_out"}, kOnnxDomain);
  builder.MakeOutput<int64_t>("nonzero_out", std::vector<int64_t>{1, 5});
  builder.Make1DInitializer<int64_t>("reshape_shape", {5});
  builder.AddNode("reshape_node", "Reshape", {"nonzero_out", "reshape_shape"}, {"indices_i64"}, kOnnxDomain);
  builder.AddNode("cast_node", "Cast", {"indices_i64"}, {"indices_i32"}, kOnnxDomain,
                  {MakeAttribute("to", int64_t{ONNX_NAMESPACE::TensorProto_DataType_INT32})});
  builder.MakeInitializer<int32_t>("data1", {5}, {10, 20, 30, 40, 50});
  builder.AddNode("gather_node1", "Gather", {"data1", "indices_i32"}, {"output1"}, kOnnxDomain,
                  {MakeAttribute("axis", int64_t{0})});
  builder.MakeOutput<int32_t>("output1", std::vector<int64_t>{5});
  builder.MakeInitializer<int32_t>("data2", {5}, {100, 200, 300, 400, 500});
  builder.AddNode("gather_node2", "Gather", {"data2", "indices_i32"}, {"output2"}, kOnnxDomain,
                  {MakeAttribute("axis", int64_t{0})});
  builder.MakeOutput<int32_t>("output2", std::vector<int64_t>{5});
}

}  // namespace test
}  // namespace onnxruntime
