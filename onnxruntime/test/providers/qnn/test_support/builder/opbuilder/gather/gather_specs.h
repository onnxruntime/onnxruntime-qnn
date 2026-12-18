// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/test_support/builder/opbuilder/nonzero/nonzero_specs.h"

namespace onnxruntime {
namespace test {

inline const NonZeroSpec& GetNonZeroGatherSpec() {
  static const NonZeroSpec spec{
      "NonZero_Gather_1D_Int32", NonZeroInputKind::Float, {5}, {1, 2, 3, 4, 5}, {}, 13, 5};
  return spec;
}

}  // namespace test
}  // namespace onnxruntime
