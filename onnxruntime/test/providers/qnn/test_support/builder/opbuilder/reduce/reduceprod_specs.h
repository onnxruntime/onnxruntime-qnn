// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_specs.h"

namespace onnxruntime {
namespace test {

// The legacy opset-18 slight-inaccuracy case shares this translation contract.
// Its CPU-backend-only numerical tolerance is intentionally not migrated.
inline const std::vector<ReduceSpec> kReduceProdComponentSpecs{
    {"ReduceProdOpset18", "ReduceProd", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, -8.2f, 0.0f, 10.0f}},
    {"ReduceProdOpset13", "ReduceProd", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true, ReduceInputKind::Values, -10.0f, 10.0f, {-10.0f, -8.2f, 0.0f, 10.0f}},
};

}  // namespace test
}  // namespace onnxruntime
