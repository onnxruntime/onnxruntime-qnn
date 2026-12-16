// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <vector>

namespace onnxruntime {
namespace test {

struct SimpleMinFoldSpec {
  const char* name;
  const char* op;
  size_t input_count;
  bool broadcast;
  bool int64;
};

// Common lowering exposed by legacy CPU cases, without CPU numerical parity.
inline const std::vector<SimpleMinFoldSpec> kSimpleMinFoldSpecs = {
    {"VariadicOp_Min_3Inputs_Int64Output", "Min", 3, false, true},
};

}  // namespace test
}  // namespace onnxruntime
