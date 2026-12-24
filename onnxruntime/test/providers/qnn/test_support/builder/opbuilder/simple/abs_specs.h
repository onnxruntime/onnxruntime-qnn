// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QnnOpDef.h"

namespace onnxruntime::test {

struct AbsSpec {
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

inline const AbsSpec kAbsQDQU8LegacySpec = {
    "QDQU8_Legacy", "UnaryOp_Abs", {1, 2, 3}, -10.0f, 10.0f, 6, {}, 13, false, QNN_OP_ELEMENT_WISE_ABS};

inline const AbsSpec kAbsQDQU16LegacySpec = {
    "QDQU16_Legacy", "UnaryOp_Abs_U16", {1, 2, 3}, -10.0f, 10.0f, 6, {}, 13, true, QNN_OP_ELEMENT_WISE_ABS};

inline const AbsSpec kAbsQDQU8ZeroAndSignedValuesSpec = {
    "QDQU8_ZeroAndSignedValues", "Abs_QDQU8_ZeroAndSignedValues", {1, 2, 3}, 0.0f, 0.0f, 6, {-10.0f, -2.0f, -0.0f, 0.0f, 2.0f, 10.0f}, 13, false, QNN_OP_ELEMENT_WISE_ABS};

}  // namespace onnxruntime::test
