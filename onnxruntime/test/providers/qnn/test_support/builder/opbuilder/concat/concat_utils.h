// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/concat/concat_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline std::vector<TestInputDef<float>> MakeConcatInputs(const ConcatSpec& spec) {
  std::vector<TestInputDef<float>> inputs;
  inputs.reserve(spec.inputs.size());
  for (const auto& input : spec.inputs) {
    if (input.empty) {
      inputs.emplace_back(input.shape, input.initializer, std::vector<float>{});
    } else {
      inputs.emplace_back(input.shape, input.initializer, input.min, input.max);
    }
  }
  return inputs;
}

inline std::vector<std::vector<float>> MakeConcatInputData(const ConcatSpec& spec) {
  // Match ModelTestBuilder: one generator seeded once per model, in input order.
  RandomValueGenerator random{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  std::vector<std::vector<float>> data;
  data.reserve(spec.inputs.size());
  for (const auto& input : spec.inputs) {
    data.push_back(input.empty ? std::vector<float>{}
                               : random.Uniform<float>(input.shape, input.min, input.max));
  }
  return data;
}

inline QuantParams<uint8_t> ComputeConcatOutputQuantParams(const std::vector<std::vector<float>>& input_data) {
  // Concatenation preserves all values, so the output extrema are the extrema across the feeds.
  std::vector<float> values;
  for (const auto& input : input_data) {
    values.insert(values.end(), input.begin(), input.end());
  }
  return GetDataQuantParams<uint8_t>(gsl::span<const float>(values));
}

inline void AssertConcatTensorQuantization(const nlohmann::json& tensor, QuantParams<uint8_t> expected) {
  const auto& quant = tensor.at("quant_params");
  ASSERT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  const auto& params = quant.at("scale_offset");
  EXPECT_FLOAT_EQ(params.at("scale").get<float>(), expected.scale);
  EXPECT_EQ(params.at("offset"), -static_cast<int32_t>(expected.zero_point));
}

inline void AssertConcatGraph(const nlohmann::json& json, const ConcatSpec& spec, bool session_graph) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const auto& tensors = graph.at("tensors");
  const auto is_concat = [](const auto& node) { return node.at("type") == QNN_OP_CONCAT; };
  const auto concat = std::find_if(nodes.begin(), nodes.end(), is_concat);
  ASSERT_NE(concat, nodes.end());
  ASSERT_EQ(std::count_if(nodes.begin(), nodes.end(), is_concat), 1);

  const auto inputs = concat->at("input_names").get<std::vector<std::string>>();
  const auto outputs = concat->at("output_names").get<std::vector<std::string>>();
  ASSERT_EQ(outputs.size(), 1u);
  const auto definitions = MakeConcatInputs(spec);
  const auto dtype = static_cast<uint32_t>(spec.qdq ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_32);
  size_t input_slot = 0;
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    const auto& input = spec.inputs[i];
    if (input.empty) {
      continue;
    }
    ASSERT_LT(input_slot, inputs.size());
    const auto& edge = inputs[input_slot++];
    const auto suffix = std::to_string(i);
    if (session_graph && spec.qdq) {
      const std::vector<std::string> feed{"quant_input_defs_" + suffix};
      const std::vector<std::string> produced{edge};
      EXPECT_EQ(std::count_if(nodes.begin(), nodes.end(), [&](const auto& node) {
                  return node.at("type") == QNN_OP_QUANTIZE && node.at("input_names") == feed &&
                         node.at("output_names") == produced;
                }),
                1);
    } else {
      EXPECT_EQ(edge, (session_graph ? "input_defs_1_" : "input_") + suffix);
    }
    AssertQnnGraphTensor(tensors.at(edge), input.shape, dtype);
    if (spec.qdq) {
      AssertConcatTensorQuantization(tensors.at(edge), GetTestInputQuantParams<uint8_t>(definitions[i]));
    }
  }
  // Includes both empty cases: no edge is left over for the dropped operand.
  EXPECT_EQ(inputs.size(), input_slot);
  const auto& output = outputs.front();
  if (session_graph && spec.qdq) {
    EXPECT_EQ(std::count_if(nodes.begin(), nodes.end(), [&](const auto& node) {
                return node.at("type") == QNN_OP_DEQUANTIZE && node.at("input_names") == std::vector<std::string>{output} &&
                       node.at("output_names") == std::vector<std::string>{"qdq_out_dq_out"};
              }),
              1);
  } else {
    EXPECT_EQ(output, session_graph ? "Y" : "output");
  }

  const auto& axis = concat->at("scalar_params").at(QNN_OP_CONCAT_PARAM_AXIS);
  EXPECT_EQ(axis.at(std::to_string(QNN_DATATYPE_UINT_32)), spec.canonical_axis);
  AssertQnnGraphTensor(tensors.at(output), spec.output_shape, dtype);
  if (spec.qdq) {
    AssertConcatTensorQuantization(tensors.at(output), ComputeConcatOutputQuantParams(MakeConcatInputData(spec)));
  }
}

}  // namespace onnxruntime::test
