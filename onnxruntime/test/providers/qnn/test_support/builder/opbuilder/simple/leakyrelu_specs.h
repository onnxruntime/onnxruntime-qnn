// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "onnxruntime_c_api.h"
#include "test/providers/qnn/test_support/qnn_test_data.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime {
namespace test {

// Shared identities and setup for paired graph and numerical scenarios.
struct LeakyReluSpec {
  const char* name;
  int opset;
  ONNXTensorElementDataType dtype;
  std::vector<int64_t> shape;
  std::vector<float> input_data;
  float alpha;
};

inline const std::vector<LeakyReluSpec> kLeakyReluSpecs = {
    {"U8_OpSet15", 15, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {1, 2, 3}, {-40.0f, -20.0f, 0.0f, 10.0f, 30.0f, 40.0f}, 0.2f},
    {"U8_OpSet16", 16, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {1, 2, 3}, {-40.0f, -20.0f, 0.0f, 10.0f, 30.0f, 40.0f}, 0.2f},
    {"FP16_OpSet16", 16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {1, 2, 3}, {-40.0f, -20.0f, 1.0f, 10.0f, 30.0f, 40.0f}, 0.2f},
};

// Use the same range-derived quantization as the legacy numerical helpers.
inline QnnTestQparams GetLeakyReluInputQparams(const LeakyReluSpec& spec) {
  return ComputeTestQparams(spec.input_data, QnnTestQuantType::UInt8);
}

inline QnnTestQparams GetLeakyReluOutputQparams(const LeakyReluSpec& spec) {
  auto output = spec.input_data;
  for (auto& value : output) {
    if (value < 0.0f) value *= spec.alpha;
  }
  return ComputeTestQparams(output, QnnTestQuantType::UInt8);
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {

// Models the operator boundary after QDQ grouping; no numerical inference.
// Keep this helper local to the TU that owns its initializer registry.
inline MockNodeUnit MakeLeakyReluNode(const LeakyReluSpec& spec, bool explicit_alpha = true) {
  const int since_version = spec.opset < 16 ? 6 : 16;
  std::vector<FakeOpAttr> attrs;
  if (explicit_alpha) attrs.push_back(FakeOpAttr::MakeFloat("alpha", spec.alpha));
  g_mock_init_reg.clear();
  if (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    const auto input_params = GetLeakyReluInputQparams(spec);
    const auto output_params = GetLeakyReluOutputQparams(spec);
    auto input_scale = g_mock_init_reg.AddScalarFloat("input_scale", input_params.scale);
    auto input_zp = g_mock_init_reg.AddScalarUint8("input_zp", static_cast<uint8_t>(input_params.zero_point));
    auto output_scale = g_mock_init_reg.AddScalarFloat("output_scale", output_params.scale);
    auto output_zp = g_mock_init_reg.AddScalarUint8("output_zp", static_cast<uint8_t>(output_params.zero_point));
    auto input = MakeMockQDQIODef("data", spec.dtype, spec.shape, input_scale, input_zp);
    auto output = MakeMockQDQIODef("output", spec.dtype, spec.shape, output_scale, output_zp);
    return MakeMockQDQNodeUnit("LeakyRelu", {input}, {output}, "LeakyRelu_node", "", since_version, 0,
                               std::move(attrs));
  }
  return MakeMockNodeUnit("LeakyRelu", {MakeMockIODef("data", spec.dtype, spec.shape)},
                          {MakeMockIODef("output", spec.dtype, spec.shape)}, "LeakyRelu_node", "",
                          since_version, 0, std::move(attrs));
}

}  // namespace
#endif

}  // namespace test
}  // namespace onnxruntime
