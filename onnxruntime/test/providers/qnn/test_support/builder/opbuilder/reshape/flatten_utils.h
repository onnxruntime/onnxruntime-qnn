// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_graph_assertions.h"

namespace onnxruntime::test {

inline std::vector<FlattenSpec> MakeFlattenHtpSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile != FlattenProfile::Float) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<FlattenSpec> MakeFlattenComponentSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile == FlattenProfile::Float) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<FlattenSpec> MakeFlattenOpBuilderSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile == FlattenProfile::Int32) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<FlattenSpec> MakeFlattenSessionSpecs() {
  std::vector<FlattenSpec> specs;
  for (const auto& spec : kFlattenSpecs) {
    if (spec.profile == FlattenProfile::QdqU8 || spec.profile == FlattenProfile::QdqU16 ||
        spec.profile == FlattenProfile::QdqU8GraphIO) specs.push_back(spec);
  }
  return specs;
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeFlattenAttributes(const FlattenSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
  if (spec.axis) attrs.push_back(MakeAttribute("axis", *spec.axis));
  return attrs;
}

inline TestInputDef<float> MakeFlattenInput(const FlattenSpec& spec) {
  TestInputDef<float> input(spec.input_shape, false, MakeRandomFloatInput(spec.input_shape, spec.input_data));
  input.OverrideValueRange(spec.input_data.min, spec.input_data.max);
  return input;
}

template <typename QType>
inline GetTestQDQModelFn<QType> BuildFlattenQDQModel(const FlattenSpec& spec, const TestInputDef<float>& input) {
  const auto values = MakeRandomFloatInput(spec.input_shape, spec.input_data);
  constexpr auto quant_type = std::is_same_v<QType, uint16_t> ? QnnTestQuantType::UInt16 : QnnTestQuantType::UInt8;
  const auto expected = ComputeTestQparams(values, quant_type);
  const auto build = BuildQDQOpTestCase<QType>("flatten_node", "Flatten", {input}, {}, MakeFlattenAttributes(spec),
                                               kOnnxDomain, std::is_same_v<QType, uint16_t>);
  return [build, values, expected](ModelTestBuilder& builder, std::vector<QuantParams<QType>>& output_qparams) {
    ASSERT_EQ(output_qparams.size(), 1u);
    EXPECT_FLOAT_EQ(output_qparams[0].scale, expected.scale);
    EXPECT_EQ(output_qparams[0].zero_point, expected.zero_point);
    build(builder, output_qparams);
    const auto& actual = builder.feeds_.at("quant_input_defs_0");
    ASSERT_EQ(actual.GetTensorTypeAndShapeInfo().GetElementCount(), values.size());
    EXPECT_TRUE(std::equal(values.begin(), values.end(), actual.GetTensorData<float>()));
  };
}

template <typename ModelBuilder>
inline void BuildFlattenQDQU8GraphIOModel(ModelBuilder& builder, const FlattenSpec& spec) {
  builder.template MakeInput<uint8_t>("X", spec.input_shape, 0, 255);
  builder.template AddDequantizeLinearNode<uint8_t>("dq", "X", 1.0f, 0, "dq_out");
  builder.AddNode("flatten", "Flatten", {"dq_out"}, {"flatten_out"}, "",
                  {builder.MakeScalarAttribute("axis", *spec.axis)});
  builder.template AddQuantizeLinearNode<uint8_t>("q", "flatten_out", 1.0f, 0, "Y");
  builder.MakeOutput("Y");
}

inline void AssertFlattenGraph(const nlohmann::json& json, const FlattenSpec& spec,
                               const std::string& expected_input = "", const std::string& expected_output = "") {
  const auto& graph = json.at("graph");
  const nlohmann::json* reshape = nullptr;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == "Reshape") {
      ASSERT_EQ(reshape, nullptr);
      reshape = &node;
    }
  }
  ASSERT_NE(reshape, nullptr);
  ASSERT_EQ(reshape->at("input_names").size(), 1u);
  ASSERT_EQ(reshape->at("output_names").size(), 1u);
  const auto input_name = reshape->at("input_names")[0].get<std::string>();
  const auto output_name = reshape->at("output_names")[0].get<std::string>();
  if (!expected_input.empty()) {
    EXPECT_EQ(input_name, expected_input);
  }
  if (!expected_output.empty()) {
    EXPECT_EQ(output_name, expected_output);
  }
  const bool graph_io = spec.profile == FlattenProfile::QdqU8GraphIO;
  const bool standalone_qdq = spec.profile == FlattenProfile::QdqU8 || spec.profile == FlattenProfile::QdqU16;
  const auto dtype = spec.profile == FlattenProfile::Int32 ? QNN_DATATYPE_INT_32
                     : graph_io                            ? QNN_DATATYPE_UFIXED_POINT_8
                                                           : QNN_DATATYPE_FLOAT_32;
  ASSERT_NO_FATAL_FAILURE(AssertFlattenReshapeGraph(json, input_name, output_name, spec.input_shape,
                                                    spec.output_shape, dtype, !standalone_qdq, standalone_qdq));
  const auto& input = graph.at("tensors").at(input_name);
  const auto& output = graph.at("tensors").at(output_name);
  if (standalone_qdq) {
    // Distinct input and output scales prevent QDQ grouping for Flatten.
    const bool u16 = spec.profile == FlattenProfile::QdqU16;
    const auto quant_type = u16 ? QnnTestQuantType::UInt16 : QnnTestQuantType::UInt8;
    const auto quant_dtype = u16 ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
    const auto input_qparams = ComputeTestQparams(spec.input_data.min, spec.input_data.max, quant_type);
    const auto output_qparams = ComputeTestQparams(MakeRandomFloatInput(spec.input_shape, spec.input_data), quant_type);
    EXPECT_EQ(input.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(output.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantizedInput(json, input_name, spec.input_shape, quant_dtype,
                                                         input_qparams.scale, -static_cast<int32_t>(input_qparams.zero_point)));
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantizedOutput(json, output_name, spec.output_shape, quant_dtype,
                                                          output_qparams.scale, -static_cast<int32_t>(output_qparams.zero_point)));
    return;
  }
  if (graph_io) {
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(input, 1.0f, 0));
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParams(output, 1.0f, 0));
  }
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_name, true, spec.input_shape, dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, output_name, false, spec.output_shape, dtype));
}

}  // namespace onnxruntime::test
