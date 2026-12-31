// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <vector>

#include "onnxruntime_c_api.h"

namespace onnxruntime {
namespace test {

struct ReduceL2Spec {
  const char* name;
  ONNXTensorElementDataType qdq_dtype;
  std::vector<int64_t> input_shape;
  // Random data uses the maintained ModelTestBuilder generator/seed (2345).
  // Otherwise, use legacy GetFloatDataInRange over the same bounds and count.
  bool random_input;
  float minimum;
  float maximum;
  std::vector<int64_t> axes;
  bool keepdims;
  int opset;
  bool use_ms_domain_qdq;
  bool noop_with_empty_axes = false;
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

struct ReduceL2SharedAxesSpec {
  ReduceL2Spec reduction;
  std::vector<float> input_a;
  std::vector<float> input_b;
  std::vector<float> expected_output;
  float absolute_tolerance;
};

// Each row is a Pythagorean triple: norm(A) + norm(B) = {5 + 17, 13 + 25}.
inline const ReduceL2SharedAxesSpec kReduceL2SharedAxesSpec{
    {"SharedAxesInitializer_TwoReductions", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {2, 2}, false, 0.0f, 0.0f, {1}, false, 18, false},
    {3.0f, 4.0f, 5.0f, 12.0f},
    {8.0f, 15.0f, 7.0f, 24.0f},
    {22.0f, 38.0f},
    1e-4f};

}  // namespace test
}  // namespace onnxruntime
