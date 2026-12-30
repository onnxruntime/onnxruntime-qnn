// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QnnOpDef.h"

namespace onnxruntime::test {

struct RoundSpec {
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

inline const RoundSpec kRoundQDQU8LegacySpec = {
    "QDQU8_Legacy", "UnaryOp_Round", {1, 2, 3}, -9.0f, 9.0f, 6, {}, 11, false, QNN_OP_ELEMENT_WISE_ROUND};

}  // namespace onnxruntime::test
