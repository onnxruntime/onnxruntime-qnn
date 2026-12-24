// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>
#include <optional>
#include <string>
#include <type_traits>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/sum_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline std::vector<TestInputDef<float>> MakeSumInputs(const SimpleSumSpec& spec) {
  if (spec.broadcast) {
    return {TestInputDef<float>({2, 3, 4}, false, GetFloatDataInRange(-10.0f, 10.0f, 24)),
            TestInputDef<float>({4}, false, GetFloatDataInRange(-10.0f, 10.0f, 4)),
            TestInputDef<float>({3, 1}, false, GetFloatDataInRange(-10.0f, 10.0f, 3))};
  }
  // Keep RandomData rather than substituting interpolated or fixed inputs.
  // Each ModelTestBuilder consumes draws in input-index order, as in legacy.
  return std::vector<TestInputDef<float>>(spec.input_count,
                                          TestInputDef<float>({1, 2, 2, 2}, false, -10.0f, 10.0f));
}

inline GetTestModelFn BuildSumFp32Model(const SimpleSumSpec& spec) {
  return BuildOpTestCase<float>("Sum_node", "Sum", MakeSumInputs(spec), {}, {});
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildSumQDQModel(
    const SimpleSumSpec& spec, std::optional<QuantParams<QType>>* observed_output = nullptr) {
  const auto build = BuildQDQOpTestCase<QType>("Sum_node", "Sum", MakeSumInputs(spec), {}, {},
                                               kOnnxDomain, spec.uint16);
  return [build, observed_output](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& output_qparams) {
    ASSERT_EQ(output_qparams.size(), 1u);
    if (observed_output) *observed_output = output_qparams[0];
    build(builder, output_qparams);
  };
}

inline ProviderOptions MakeSumProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

template <typename QType>
inline void AssertSumGraph(const nlohmann::json& json, const SimpleSumSpec& spec,
                           const std::optional<QuantParams<QType>>& output_qparams) {
  EXPECT_EQ(spec.uint16, (std::is_same_v<QType, uint16_t>));
  const auto quant_dtype = spec.uint16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto inputs = MakeSumInputs(spec);
  std::vector<std::vector<int64_t>> shapes;
  for (const auto& input : inputs) shapes.push_back(input.GetShape());
  const auto output_shape = spec.broadcast ? std::vector<int64_t>{2, 3, 4} : std::vector<int64_t>{1, 2, 2, 2};
  std::vector<std::string> input_names;
  std::string output_name;
  ASSERT_NO_FATAL_FAILURE(AssertVariadicAddGraph(json, shapes, output_shape,
                                                 QNN_DATATYPE_FLOAT_32,
                                                 input_names, output_name));
  for (size_t index = 0; index < input_names.size(); ++index) {
    const auto params = GetTestInputQuantParams<QType>(inputs[index]);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantizedInput(json, input_names[index], shapes[index], quant_dtype,
                                                         params.scale, -static_cast<int32_t>(params.zero_point)));
  }
  ASSERT_TRUE(output_qparams.has_value());
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantizedOutput(json, output_name, output_shape, quant_dtype,
                                                        output_qparams->scale, -static_cast<int32_t>(output_qparams->zero_point)));
}

}  // namespace test
}  // namespace onnxruntime
