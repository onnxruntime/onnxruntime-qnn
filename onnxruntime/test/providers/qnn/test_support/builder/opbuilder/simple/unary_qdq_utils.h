// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

template <typename Spec>
inline std::vector<TestInputDef<float>> MakeUnaryQDQInputs(const Spec& spec) {
  const auto data = spec.input_values.empty()
                        ? GetFloatDataInRange(spec.input_min, spec.input_max, spec.element_count)
                        : spec.input_values;
  return {TestInputDef<float>(spec.shape, false, data)};
}

template <typename Spec>
inline GetTestModelFn BuildUnaryFp32Model(const std::string& onnx_op_type, const Spec& spec) {
  return BuildOpTestCase<float>(onnx_op_type + "_node", onnx_op_type, MakeUnaryQDQInputs(spec), {}, {});
}

template <typename QType, typename Spec>
inline GetTestQDQModelFn<QType> BuildUnaryQDQModel(
    const std::string& onnx_op_type, const Spec& spec,
    const std::shared_ptr<std::vector<QuantParams<QType>>>& output_params) {
  auto model = BuildQDQOpTestCase<QType>(onnx_op_type + "_node", onnx_op_type, MakeUnaryQDQInputs(spec),
                                         {}, {}, kOnnxDomain, spec.uint16);
  // Observe the parameters derived from this target's actual CPU F32 output.
  // Do not substitute Linux baseline constants for Log/Exp or other targets.
  return [model, output_params](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& params) {
    ASSERT_EQ(params.size(), 1u);
    *output_params = params;
    model(builder, params);
  };
}

inline ProviderOptions MakeUnaryQDQProviderOptions() {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  return options;
}

template <typename QType, typename Spec>
inline void AssertUnaryQDQGraph(const nlohmann::json& graph, const Spec& spec,
                                const std::vector<QuantParams<QType>>& output_params) {
  ASSERT_EQ(output_params.size(), 1u);
  const auto inputs = MakeUnaryQDQInputs(spec);
  const auto input_params = GetTestInputQuantParams<QType>(inputs[0]);
  const auto dtype = spec.uint16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  AssertQnnUnaryGraph(graph, spec.qnn_op_type, spec.shape, dtype,
                      input_params.scale, -static_cast<int32_t>(input_params.zero_point),
                      output_params[0].scale, -static_cast<int32_t>(output_params[0].zero_point));
}

}  // namespace onnxruntime::test
