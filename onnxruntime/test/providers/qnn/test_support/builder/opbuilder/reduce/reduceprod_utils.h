// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduceprod_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline void AssertReduceProdGraph(const nlohmann::json& graph, const ReduceProdSpec& spec) {
  AssertQnnReduceGraph(graph, "ReduceProd", spec.input_shape, spec.output_shape, spec.axes, QNN_DATATYPE_FLOAT_32, spec.keepdims);
}

}  // namespace onnxruntime::test
