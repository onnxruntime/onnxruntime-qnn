// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QnnOpDef.h"

namespace onnxruntime::test {

struct LogSpec {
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

inline const LogSpec kLogQDQU8LegacySpec = {
    "QDQU8_Legacy", "UnaryOp_Log", {1, 2, 3}, 0.0f, 0.0f, 6, {3.14159f, 100.88436f, 10.542863f, 9.1f, 1.05622f, 3.14159f}, 11, false, QNN_OP_ELEMENT_WISE_LOG};

inline const LogSpec kLogQDQU16LegacySpec = {
    "QDQU16_Legacy", "UnaryOp_Log_U16", {1, 2, 3}, 1.0f, 128.0f, 6, {}, 11, true, QNN_OP_ELEMENT_WISE_LOG};

}  // namespace onnxruntime::test
