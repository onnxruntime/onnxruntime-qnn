// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/gelu_graph_params.h"
#include "test/providers/qnn/qnn_node_group/gelu_scenario_utils.h"

namespace onnxruntime {
namespace test {
namespace gelu_test {
template <typename QType>
GeluGraphQuantization DirectQuantization(const GeluSpec& spec) {
  const auto input = GetTestInputQuantParams<QType>(GeluInput(spec));
  const auto output = GeluOutputQuantParams<QType>(spec)[0];
  return {input.scale, input.zero_point, output.scale, output.zero_point};
}
GeluGraphQuantization GetDirectGeluGraphQuantization(const GeluSpec& spec) {
  if (spec.kind != GeluKind::Direct) throw std::runtime_error("Direct Gelu quantization requires a direct scenario");
  return spec.quant == GeluQuant::U8 ? DirectQuantization<uint8_t>(spec) : DirectQuantization<uint16_t>(spec);
}
}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
#endif
