// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/cumsum/cumsum_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeCumSumAttributes() {
  return {MakeAttribute("exclusive", int64_t{0}), MakeAttribute("reverse", int64_t{0})};
}

inline GetTestModelFn BuildCumSumFp32Model(const CumSumSpec& spec) {
  const TestInputDef<float> input{{3, 2}, false, kCumSumInputData};
  if (spec.axis_is_int64) {
    return BuildOpTestCase<float, int64_t>("cumsum", "CumSum", {input},
                                           {TestInputDef<int64_t>({}, true, {spec.axis})}, MakeCumSumAttributes());
  }
  return BuildOpTestCase<float, int32_t>("cumsum", "CumSum", {input},
                                         {TestInputDef<int32_t>({}, true, {static_cast<int32_t>(spec.axis)})},
                                         MakeCumSumAttributes());
}

inline GetTestQDQModelFn<uint8_t> BuildCumSumQDQU8Model(
    const CumSumSpec& spec, std::optional<QuantParams<uint8_t>>* observed_output = nullptr) {
  return [axis = static_cast<int32_t>(spec.axis), observed_output](
             ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    ASSERT_EQ(output_qparams.size(), 1u);
    if (observed_output) *observed_output = output_qparams[0];
    const TestInputDef<float> input{{3, 2}, false, kCumSumInputData};
    MakeTestInput(builder, "input", input);
    const auto qparams = GetTestInputQuantParams<uint8_t>(input);
    const auto input_qdq = AddQDQNodePair<uint8_t>(builder, "qdq_in", "input", qparams.scale, qparams.zero_point);
    builder.MakeScalarInitializer("axis", axis);
    builder.AddNode("cumsum", "CumSum", {input_qdq, "axis"}, {"cumsum_out"}, "", MakeCumSumAttributes());
    AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "qdq_out", "cumsum_out",
                                                   output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

inline void AssertCumSumGraph(const nlohmann::json& json, const CumSumSpec& spec,
                              const std::optional<QuantParams<uint8_t>>& output_qparams = {}) {
  const auto& graph = json.at("graph");
  const nlohmann::json* cumulative_sum = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == "CumulativeSum") {
      ASSERT_EQ(cumulative_sum, nullptr);
      cumulative_sum = &node;
    }
  }
  ASSERT_NE(cumulative_sum, nullptr);
  ASSERT_EQ(cumulative_sum->at("input_names").size(), 1u);
  ASSERT_EQ(cumulative_sum->at("output_names").size(), 1u);
  const auto input_name = cumulative_sum->at("input_names")[0].get<std::string>();
  const auto output_name = cumulative_sum->at("output_names")[0].get<std::string>();
  EXPECT_NE(input_name, output_name);
  const auto& params = cumulative_sum->at("scalar_params");
  EXPECT_EQ(params.at("axis").at(std::to_string(QNN_DATATYPE_UINT_32)), spec.axis < 0 ? spec.axis + 2 : spec.axis);
  EXPECT_EQ(params.at("exclusive").at(std::to_string(QNN_DATATYPE_BOOL_8)), 0);
  EXPECT_EQ(params.at("reverse").at(std::to_string(QNN_DATATYPE_BOOL_8)), 0);
  const std::vector<int64_t> shape{3, 2};
  const auto& input = graph.at("tensors").at(input_name);
  const auto& output = graph.at("tensors").at(output_name);
  uint32_t boundary_dtype = QNN_DATATYPE_FLOAT_32;
  if (spec.data_type == CumSumDataType::UInt8) {
    AssertQnnGraphTensor(input, shape, QNN_DATATYPE_UFIXED_POINT_8);
    AssertQnnGraphTensor(output, shape, QNN_DATATYPE_UFIXED_POINT_8);
    const auto input_qparams = GetTestInputQuantParams<uint8_t>(TestInputDef<float>{shape, false, kCumSumInputData});
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(input, input_qparams.scale, -static_cast<int32_t>(input_qparams.zero_point)));
    ASSERT_TRUE(output_qparams.has_value());
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(output, output_qparams->scale, -static_cast<int32_t>(output_qparams->zero_point)));
    if (input.at("type") == QNN_TENSOR_TYPE_APP_WRITE) boundary_dtype = QNN_DATATYPE_UFIXED_POINT_8;
  } else {
    const auto dtype = input.at("data_type").get<uint32_t>();
    ASSERT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
    AssertQnnGraphTensor(input, shape, dtype);
    AssertQnnGraphTensor(output, shape, dtype);
    EXPECT_EQ(input.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(output.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_name, true, shape, boundary_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, output_name, false, shape, boundary_dtype));
}

}  // namespace onnxruntime::test
