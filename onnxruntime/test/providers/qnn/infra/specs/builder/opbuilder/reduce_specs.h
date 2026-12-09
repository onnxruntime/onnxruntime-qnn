// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "onnxruntime_c_api.h"

namespace onnxruntime {
namespace test {

struct ReduceL2Spec {
  const char* name;
  ONNXTensorElementDataType qdq_dtype;
  std::vector<int64_t> input_shape;
  bool random_input;
  float minimum;
  float maximum;
  std::vector<int64_t> axes;
  bool keepdims;
  int opset;
  bool use_ms_domain_qdq;
};

// Exact legacy identities, including distinct opsets, dtype and keepdims profiles.
inline const std::vector<ReduceL2Spec> kReduceL2FloatSpecs{
    {"ReduceL2Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, false},
    {"ReduceL2Opset13", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 13, false},
};
inline const std::vector<ReduceL2Spec> kReduceL2QDQSpecs{
    {"ReduceL2U8Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, false},
    {"ReduceL2S8Opset13", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {3, 3}, false, -10.0f, 20.0f, {0, 1}, true, 13, false},
    {"ReduceL2U8Opset13_NoKeepDims", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {3, 3}, false, -10.0f, 10.0f, {1}, false, 13, false},
    {"ReduceL2U16Opset18", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, {2, 2}, true, -10.0f, 10.0f, {0, 1}, true, 18, true},
};

inline std::vector<int64_t> ReduceL2OutputShape(const ReduceL2Spec& spec) {
  std::vector<int64_t> output;
  for (size_t index = 0; index < spec.input_shape.size(); ++index) {
    bool reduced = false;
    for (auto axis : spec.axes) {
      if (axis < 0) axis += static_cast<int64_t>(spec.input_shape.size());
      if (axis == static_cast<int64_t>(index)) reduced = true;
    }
    if (!reduced)
      output.push_back(spec.input_shape[index]);
    else if (spec.keepdims)
      output.push_back(1);
  }
  return output;
}

}  // namespace test
}  // namespace onnxruntime
