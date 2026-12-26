// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

#include "QnnOpDef.h"

namespace onnxruntime::test {

enum class ScatterElementsType { Float,
                                 Int32,
                                 U8 };

struct ScatterElementsSpec {
  const char* name;
  ScatterElementsType type;
  const char* reduction;
  uint32_t qnn_reduction;
  int opset;
};

inline constexpr std::array<ScatterElementsSpec, 7> kScatterElementsSpecs{{
    {"FloatDynamicNone", ScatterElementsType::Float, nullptr, QNN_OP_SCATTER_ELEMENTS_REDUCTION_NONE, 17},
    {"Int32DynamicNone", ScatterElementsType::Int32, nullptr, QNN_OP_SCATTER_ELEMENTS_REDUCTION_NONE, 17},
    {"U8DynamicNone", ScatterElementsType::U8, nullptr, QNN_OP_SCATTER_ELEMENTS_REDUCTION_NONE, 17},
    {"U8DynamicAdd", ScatterElementsType::U8, "add", QNN_OP_SCATTER_ELEMENTS_REDUCTION_ADD, 17},
    {"U8DynamicMax", ScatterElementsType::U8, "max", QNN_OP_SCATTER_ELEMENTS_REDUCTION_MAX, 18},
    {"U8DynamicMul", ScatterElementsType::U8, "mul", QNN_OP_SCATTER_ELEMENTS_REDUCTION_MUL, 17},
    {"FloatDynamicAddBreadth", ScatterElementsType::Float, "add", QNN_OP_SCATTER_ELEMENTS_REDUCTION_ADD, 17},
}};

}  // namespace onnxruntime::test
