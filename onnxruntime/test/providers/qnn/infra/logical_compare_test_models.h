// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime::test {

// Retain the actual float32 inputs in GTest results so paired random scenarios
// can be compared across runtimes without treating equal seeds as evidence.
inline void RecordLogicalCompareInputs(const ModelTestBuilder& builder) {
  for (const auto* name : {"input0", "input1"}) {
    const auto& input = builder.feeds_.at(name);
    const auto count = input.GetTensorTypeAndShapeInfo().GetElementCount();
    const float* data = input.GetTensorData<float>();
    std::ostringstream bits;
    bits << std::hex << std::setfill('0');
    for (size_t i = 0; i < count; ++i) {
      uint32_t value;
      std::memcpy(&value, &data[i], sizeof(value));
      bits << std::setw(8) << value;
    }
    ::testing::Test::RecordProperty(std::string("logical_compare_") + name + "_float32_bits", bits.str());
  }
}

// Shared verbatim legacy generators preserve seed, draw order and model setup.
// Creates a graph with a single logical operator (e.g., Equal). Used for testing CPU backend.
inline GetTestModelFn BuildLogicalOpTestCase(const std::string& op_type, const std::vector<int64_t>& shape) {
  return [op_type, shape](ModelTestBuilder& builder) {
    builder.graph_->set_name("logical_comp_graph");

    builder.MakeInput<float>("input0", shape, 0.0f, 20.0f);
    builder.MakeInput<float>("input1", shape, 0.0f, 20.0f);

    // Explicitly set output type/shape for logical comparison ops implemented as functions.
    if (op_type == "GreaterOrEqual" || op_type == "LessOrEqual") {
      builder.MakeOutput<bool>("output", shape);
    } else {
      builder.MakeOutput("output");
    }

    builder.AddNode("logical_op", op_type, {"input0", "input1"}, {"output"});
    RecordLogicalCompareInputs(builder);
  };
}

// Creates a graph with a single Q/DQ logical operator. Used for testing HTP backend.
template <typename InputQType = uint8_t>
inline GetTestModelFn BuildQDQLogicalOpTestCase(const std::string& op_type, const std::vector<int64_t>& shape) {
  return [op_type, shape](ModelTestBuilder& builder) {
    builder.graph_->set_name("qdq_logical_comp_graph");

    const InputQType zero_point = std::numeric_limits<InputQType>::max() / 2;
    constexpr float qdq_scale = 0.0038f;

    builder.MakeInput<float>("input0", shape, -1.0f, 1.0f);
    builder.MakeInput<float>("input1", shape, -1.0f, 1.0f);

    // Explicitly set output type/shape for logical comparison ops implemented as functions.
    if (op_type == "GreaterOrEqual" || op_type == "LessOrEqual") {
      builder.MakeOutput<bool>("output", shape);
    } else {
      builder.MakeOutput("output");
    }

    // input -> Q -> DQ -> Op
    std::string qdq0_output = AddQDQNodePair<InputQType>(builder, "qdq_0", "input0", qdq_scale, zero_point);
    std::string qdq1_output = AddQDQNodePair<InputQType>(builder, "qdq_1", "input1", qdq_scale, zero_point);

    // Op -> output
    builder.AddNode("logical_op", op_type, {qdq0_output, qdq1_output}, {"output"});
    RecordLogicalCompareInputs(builder);
  };
}

inline GetTestModelFn BuildQDQEqualToCastTestCase() {
  return [](ModelTestBuilder& builder) {
    builder.graph_->set_name("qdq_equal_to_cast_graph");

    constexpr uint8_t zero_point = 0;
    constexpr float qdq_scale = 0.0038f;
    const std::vector<int64_t> input_shape = {1, 3, 8, 8};

    builder.MakeInput<float>("input0", input_shape, -1.0f, 1.0f);
    builder.MakeInput<float>("input1", input_shape, -1.0f, 1.0f);
    builder.MakeOutput("output");

    // input -> Q -> DQ -> Equal
    std::string qdq0_output = AddQDQNodePair<uint8_t>(builder, "qdq_0", "input0", qdq_scale, zero_point);
    std::string qdq1_output = AddQDQNodePair<uint8_t>(builder, "qdq_1", "input1", qdq_scale, zero_point);

    builder.AddNode("equal", "Equal", {qdq0_output, qdq1_output}, {"equal_out"});

    // equal_out -> Cast -> output
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
    attrs.push_back(builder.MakeScalarAttribute(
        "to",
        static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT)));
    builder.AddNode("cast", "Cast", {"equal_out"}, {"output"}, "", attrs);
    RecordLogicalCompareInputs(builder);
  };
}

}  // namespace onnxruntime::test
