// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include "test/providers/qnn/infra/specs/builder/opbuilder/gelu_specs.h"

namespace onnxruntime {
namespace test {
namespace gelu_test {
// Plain values bridge the ORT model helpers and EP-internal snapshot source file.
struct GeluGraphQuantization {
  float input_scale;
  uint32_t input_zero_point;
  float output_scale;
  uint32_t output_zero_point;
};
GeluGraphQuantization GetDirectGeluGraphQuantization(const GeluSpec& spec);
}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
