// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/and_specs.h"

namespace onnxruntime {
namespace test {
namespace {

// The initializer registry and its stubs are private to each source file.
// Keep setup inline here so it uses the owning test's registry, not a separate
// source file's copy. Shared graph oracles live in and_graph_assertions.h.

inline void RegisterAndInitializers(const AndSpec& spec, OpBuilderTestContext& ctx) {
  g_mock_init_reg.clear();
  SetupMockInitRegistryStubs(ctx);
  if (spec.rhs_initializer) {
    MockInitSpec initializer;
    initializer.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    initializer.dims = spec.rhs_shape;
    for (bool value : spec.rhs_data) {
      initializer.raw_bytes.push_back(static_cast<uint8_t>(value));
    }
    g_mock_init_reg.Add("input_defs_1_1", std::move(initializer));
  }
}

inline std::vector<std::string> AndGraphInputNames(const AndSpec& spec) {
  return spec.rhs_initializer ? std::vector<std::string>{"input_defs_1_0"}
                              : std::vector<std::string>{"input_defs_1_0", "input_defs_1_1"};
}

inline MockNodeUnit MakeAndNodeUnit(const AndSpec& spec) {
  return MakeMockNodeUnit(
      "And",
      {MakeMockIODef("input_defs_1_0", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.lhs_shape),
       MakeMockIODef("input_defs_1_1", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.rhs_shape)},
      {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, spec.output_shape)},
      "And_node", "", /*since_version=*/7);
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
