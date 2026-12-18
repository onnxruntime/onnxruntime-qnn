// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "onnxruntime_c_api.h"

namespace onnxruntime {
namespace test {

struct ArrayFeatureExtractorSpec {
  const char* name;
  ONNXTensorElementDataType data_type;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> indices_shape;
  std::vector<int64_t> output_shape;
  std::vector<double> input_data;
  std::vector<int64_t> indices;
  bool static_indices;
  bool qnn_only = false;
};

// Preserve the individual legacy identities, including the hardware-only cases.
inline const std::vector<ArrayFeatureExtractorSpec> kArrayFeatureExtractorParitySpecs = {
    {"Float32_2D_Basic", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {3, 4}, {2}, {3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {0, 2}, true},
    {"Float32_3D", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3, 4}, {2}, {2, 3, 2}, {0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5}, {1, 3}, true},
    {"Float32_DynamicInt64Indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 6}, {3}, {4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}, {0, 2, 5}, false},
    {"Int32_2D", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, 5}, {3}, {2, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 2, 4}, true},
    {"Int64_2D", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {2, 4}, {2}, {2, 2}, {10, 20, 30, 40, 50, 60, 70, 80}, {0, 3}, true},
    // Legacy defensive behavior: CPU rejects these negative indices.
    {"Int32_2D_NegativeIndices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {3, 4}, {2}, {3, 2}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {-2, -1}, true, true},
};

inline const ArrayFeatureExtractorSpec kArrayFeatureExtractorDynamicIntegerSpec = {
    "Int32_DynamicInt64Indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2, 5}, {2}, {2, 2}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 4}, false};

inline constexpr int kArrayFeatureExtractorOnnxOpset = 9;
inline constexpr int kArrayFeatureExtractorMlOpset = 3;
inline constexpr const char* kArrayFeatureExtractorMlDomain = "ai.onnx.ml";

}  // namespace test
}  // namespace onnxruntime
