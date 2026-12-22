// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QnnOpDef.h"

namespace onnxruntime::test {

struct NegSpec {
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

inline const NegSpec kNegQDQU8LegacySpec = {
    "QDQU8_Legacy", "UnaryOp_Neg", {1, 2, 3}, -10.0f, 10.0f, 6, {}, 13, false, QNN_OP_ELEMENT_WISE_NEG};

}  // namespace onnxruntime::test
