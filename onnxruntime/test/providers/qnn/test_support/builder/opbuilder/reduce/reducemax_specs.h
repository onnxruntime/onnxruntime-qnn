// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemax_reduceprod_reducesum_specs.h"

namespace onnxruntime {
namespace test {

inline const std::vector<ReduceSpec> kReduceMaxComponentSpecs{
    {"ReduceMaxOpset18", "ReduceMax", ReduceProfile::Float, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxOpset13", "ReduceMax", ReduceProfile::Float, 13, {2, 2}, {1, 1}, {0, 1}, true},
};

inline const std::vector<ReduceSpec> kReduceMaxHtpSpecs{
    {"ReduceMaxU8Opset18", "ReduceMax", ReduceProfile::U8, 18, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxU8Opset13", "ReduceMax", ReduceProfile::U8, 13, {2, 2}, {1, 1}, {0, 1}, true},
    {"ReduceMaxS8Opset18", "ReduceMax", ReduceProfile::S8, 18, {3, 3}, {1, 1}, {0, 1}, true, ReduceInputKind::EvenlySpaced},
};

}  // namespace test
}  // namespace onnxruntime
