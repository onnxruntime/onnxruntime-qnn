// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

#include "QnnOpDef.h"

namespace onnxruntime::test {

struct ScatterNDSpec {
  const char* name;
  const char* reduction;
  uint32_t qnn_reduction;
};

inline constexpr std::array<ScatterNDSpec, 3> kScatterNDSpecs{{
    {"Int64DynamicNone", nullptr, QNN_OP_SCATTER_ND_REDUCTION_NONE},
    {"Int64DynamicAdd", "add", QNN_OP_SCATTER_ND_REDUCTION_ADD},
    {"Int64DynamicMul", "mul", QNN_OP_SCATTER_ND_REDUCTION_MUL},
}};
inline constexpr int kScatterNDOpset = 17;

}  // namespace onnxruntime::test
