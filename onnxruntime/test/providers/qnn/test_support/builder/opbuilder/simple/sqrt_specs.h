// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QnnOpDef.h"

namespace onnxruntime::test {

struct SqrtSpec {
  const char* case_id;
  const char* golden_basename;
  std::vector<int64_t> shape;
  float input_min;
  float input_max;
  size_t element_count;
  std::vector<float> input_values;
  int opset;
  bool uint16;
  const char* qnn_op_type;
};

inline const SqrtSpec kSqrtQDQU8LegacySpec = {
    "QDQU8_Legacy", "UnaryOp_Sqrt", {1, 3, 3}, 0.0f, 20.0f, 9, {}, 13, false, QNN_OP_ELEMENT_WISE_SQUARE_ROOT};

}  // namespace onnxruntime::test
