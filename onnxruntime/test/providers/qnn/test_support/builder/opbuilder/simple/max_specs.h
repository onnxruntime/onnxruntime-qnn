// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

#include "test/providers/qnn/test_support/builder/opbuilder/simple/variadic_fold_spec.h"

namespace onnxruntime {
namespace test {

// Common lowering exposed by legacy CPU cases, without CPU numerical parity.
inline const std::vector<SimpleFoldSpec> kSimpleMaxFoldSpecs = {
    {"VariadicOp_Max_3Inputs_Int64Output", "Max", 3, false, true},
};

}  // namespace test
}  // namespace onnxruntime
