// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/lstm/lstm_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {

inline const LSTMSpec& GetLSTMSpec(const std::string& name) {
  const auto spec = std::find_if(kLSTMSpecs.begin(), kLSTMSpecs.end(),
                                 [&](const auto& value) { return name == value.name; });
  if (spec == kLSTMSpecs.end()) {
    throw std::invalid_argument("Unknown LSTM case: " + name);
  }
  return *spec;
}

inline constexpr std::array<const char*, 8> kLSTMInputNames{
    "X", "W", "R", "B", "sequence_lens", "initial_h", "initial_c", "P"};
inline constexpr std::array<const char*, 3> kLSTMOutputNames{"Y", "Y_h", "Y_c"};

inline TestInputDef<float> MakeLSTMInput(const LSTMInputSpec& spec) {
  if (!spec.present) {
    throw std::invalid_argument("Absent LSTM input has no input definition");
  }
  if (spec.data == LSTMInputData::EvenlySpaced) {
    return {spec.shape, spec.initializer,
            GetFloatDataInRange(spec.min, spec.max, SizeFromDimension(spec.shape, 0))};
  }
  return {spec.shape, spec.initializer, spec.min, spec.max};
}

inline std::vector<std::string> MakeLSTMInputNames(const LSTMSpec& spec) {
  std::vector<std::string> names;
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    if (spec.inputs[i].present && !spec.inputs[i].initializer) names.emplace_back(kLSTMInputNames[i]);
  }
  return names;
}

inline std::vector<std::string> MakeLSTMOutputNames(const LSTMSpec& spec) {
  std::vector<std::string> names;
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    if (spec.outputs[i]) names.emplace_back(kLSTMOutputNames[i]);
  }
  return names;
}

inline std::vector<int64_t> MakeLSTMOutputShape(const LSTMSpec& spec, size_t output) {
  const auto& x = spec.inputs[0].shape;
  const auto directions = spec.inputs[1].shape[0];
  if (output == 0) {
    if (spec.layout == 0) return {x[0], directions, x[1], spec.hidden_size};
    return {x[0], x[1], directions, spec.hidden_size};
  }
  if (spec.layout == 0) return {directions, x[1], spec.hidden_size};
  return {x[0], directions, spec.hidden_size};
}

inline ProviderOptions MakeLSTMProviderOptions(const LSTMSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"},
                          {"enable_htp_monolithic_lstm", spec.monolithic ? "1" : "0"}};
  // The original FP16 helper leaves graph-IO quantization at the EP default.
  if (spec.kind == LSTMDataKind::QDQU8) options["offload_graph_io_quantization"] = "0";
  return options;
}

// Newly compiled Linux x86 owners use the fixture's actual cached HTP
// architecture. Preserve LSTM's legacy <=V68 inference restriction without
// changing the maintained helper or the graph-only direct Snapshot contract.
inline bool IsLSTMUnsupportedLinuxHtpArchitecture() {
#if defined(__linux__) && defined(__x86_64__)
  return QnnHTPBackendTests::HasPlatformAttributes() &&
         QnnHTPBackendTests::GetPlatformAttributes().htp_arch <= QNN_HTP_DEVICE_ARCH_V68;
#else
  return false;
#endif
}

// One emitter serves direct models, Session Snapshot and Accuracy callbacks.
// MakeTestInput uses the same ModelTestBuilder generator for every slot, so
// dynamic inputs and initializers consume the legacy per-model draw schedule.
template <typename InputType>
inline void BuildLSTMTypedModel(ModelTestBuilder& builder, const LSTMSpec& spec,
                                const std::vector<QuantParams<InputType>>& output_qparams = {}) {
  constexpr bool kIsFp16 = std::is_same_v<InputType, Ort::Float16_t>;
  constexpr bool kIsU8 = std::is_same_v<InputType, uint8_t>;
  std::vector<std::string> inputs;
  inputs.reserve(spec.inputs.size());
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    const auto& input_spec = spec.inputs[i];
    if (!input_spec.present) {
      inputs.emplace_back("");
      continue;
    }
    const auto input = MakeLSTMInput(input_spec);
    const std::string name = kLSTMInputNames[i];
    if constexpr (kIsFp16) {
      MakeTestInput(builder, name, ConvertToFP16InputDef(input));
      inputs.push_back(name);
    } else if constexpr (kIsU8) {
      MakeTestInput(builder, name, input);
      const auto params = GetTestInputQuantParams<uint8_t>(input);
      inputs.push_back(AddQDQNodePair<uint8_t>(builder, "qdq_" + name, name,
                                               params.scale, params.zero_point));
    } else {
      MakeTestInput(builder, name, input);
      inputs.push_back(name);
    }
  }

  std::vector<std::string> outputs;
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    if (!spec.outputs[i]) {
      outputs.emplace_back("");
    } else if constexpr (kIsU8) {
      outputs.push_back(std::string("lstm_") + kLSTMOutputNames[i]);
    } else {
      outputs.emplace_back(kLSTMOutputNames[i]);
      builder.MakeOutput(outputs.back());
    }
  }
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
      builder.MakeStringAttribute("direction", spec.direction),
      builder.MakeScalarAttribute("hidden_size", spec.hidden_size),
      builder.MakeScalarAttribute("layout", spec.layout)};
  builder.AddNode("lstm", "LSTM", inputs, outputs, "", attrs);

  if constexpr (kIsU8) {
    ASSERT_EQ(output_qparams.size(), MakeLSTMOutputNames(spec).size());
    size_t present = 0;
    for (size_t i = 0; i < spec.outputs.size(); ++i) {
      if (!spec.outputs[i]) continue;
      const auto& params = output_qparams[present++];
      AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder,
                                                     std::string("qdq_") + kLSTMOutputNames[i], outputs[i],
                                                     params.scale, params.zero_point);
    }
  }
}

inline GetTestModelFn BuildLSTMFp32Model(const LSTMSpec& spec) {
  return [spec](ModelTestBuilder& builder) { BuildLSTMTypedModel<float>(builder, spec); };
}

inline GetTestModelFn BuildLSTMFp16Model(const LSTMSpec& spec) {
  return [spec](ModelTestBuilder& builder) { BuildLSTMTypedModel<Ort::Float16_t>(builder, spec); };
}

inline GetTestQDQModelFn<uint8_t> BuildLSTMQDQU8Model(
    const LSTMSpec& spec, std::vector<QuantParams<uint8_t>>* observed_output_params = nullptr) {
  return [spec, observed_output_params](ModelTestBuilder& builder,
                                        std::vector<QuantParams<uint8_t>>& output_qparams) {
    if (observed_output_params != nullptr) *observed_output_params = output_qparams;
    BuildLSTMTypedModel<uint8_t>(builder, spec, output_qparams);
  };
}

inline std::vector<const nlohmann::json*> GetLSTMNodes(const nlohmann::json& graph,
                                                       const std::string& type) {
  std::vector<const nlohmann::json*> nodes;
  for (const auto& node : graph.at("nodes")) {
    if (node.at("type") == type) nodes.push_back(&node);
  }
  return nodes;
}

inline const nlohmann::json* GetLSTMProducer(const nlohmann::json& graph, const std::string& output) {
  const nlohmann::json* producer = nullptr;
  for (const auto& node : graph.at("nodes")) {
    for (const auto& name : node.at("output_names")) {
      if (name != output) continue;
      EXPECT_EQ(producer, nullptr) << "Multiple producers of " << output;
      producer = &node;
    }
  }
  return producer;
}

inline nlohmann::json GetLSTMScalar(const nlohmann::json& node, const std::string& name) {
  const auto& scalar = node.at("scalar_params").at(name);
  EXPECT_EQ(scalar.size(), 1u) << name;
  return scalar.cbegin().value();
}

inline void AssertLSTMScalar(const nlohmann::json& node, const std::string& name,
                             const nlohmann::json& expected) {
  EXPECT_EQ(GetLSTMScalar(node, name), expected) << name;
}

inline void AssertLSTMFloatTensor(const nlohmann::json& tensors, const std::string& name,
                                  const std::vector<int64_t>& shape, uint32_t dtype) {
  ASSERT_TRUE(tensors.contains(name)) << name;
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at(name), shape, dtype));
  EXPECT_EQ(tensors.at(name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED) << name;
  EXPECT_EQ(tensors.at(name).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED) << name;
}

inline void AssertLSTMQuantTensor(const nlohmann::json& tensors, const std::string& name,
                                  const std::vector<int64_t>& shape, const QuantParams<uint8_t>& params) {
  ASSERT_TRUE(tensors.contains(name)) << name;
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphTensor(tensors.at(name), shape, QNN_DATATYPE_UFIXED_POINT_8));
  const auto& quant = tensors.at(name).at("quant_params");
  EXPECT_EQ(quant.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(quant.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset"), -static_cast<int32_t>(params.zero_point));
}

inline void AssertLSTMSlice(const nlohmann::json& graph, const std::string& output,
                            const std::string& input, const std::vector<std::vector<int64_t>>& ranges,
                            const std::vector<int64_t>& shape, uint32_t dtype) {
  const auto* slice = GetLSTMProducer(graph, output);
  ASSERT_NE(slice, nullptr) << output;
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*slice, "StridedSlice", {input}, {output}));
  const auto& parameters = slice->at("tensor_params").at("ranges");
  ASSERT_EQ(parameters.size(), 1u);
  const auto& parameter = parameters.cbegin().value();
  EXPECT_EQ(parameter.at("data"), nlohmann::json(ranges));
  EXPECT_EQ(parameter.at("dims"), (nlohmann::json{ranges.size(), 3}));
  // EmitStridedSlice passes is_signed=true to the production ranges wrapper.
  EXPECT_EQ(parameter.at("data_type"), QNN_DATATYPE_INT_32);
  ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*slice, "begin_mask", 0));
  ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*slice, "end_mask", 0));
  ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*slice, "shrink_axes", 1));
  ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*slice, "new_axes_mask", 0));
  ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(graph.at("tensors"), output, shape, dtype));
  EXPECT_EQ(graph.at("tensors").at(output).at("type"), QNN_TENSOR_TYPE_NATIVE);
}

inline void AssertLSTMInitialState(const nlohmann::json& graph, const std::string& output,
                                   const LSTMSpec& spec, size_t input, int64_t direction, uint32_t dtype) {
  const auto batch = spec.inputs[0].shape[1];
  const std::vector<int64_t> shape{batch, spec.hidden_size};
  ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(graph.at("tensors"), output, shape, dtype));
  if (!spec.inputs[input].present) {
    EXPECT_EQ(graph.at("tensors").at(output).at("type"), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(GetLSTMProducer(graph, output), nullptr);
    return;
  }
  const std::string source = spec.kind == LSTMDataKind::QDQU8
                                 ? std::string("qdq_") + kLSTMInputNames[input] + "_dq_out"
                                 : kLSTMInputNames[input];
  if (spec.inputs[1].shape[0] == 1) {
    const auto* reshape = GetLSTMProducer(graph, output);
    ASSERT_NE(reshape, nullptr);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*reshape, "Reshape", {source}, {output}));
  } else {
    ASSERT_NO_FATAL_FAILURE(AssertLSTMSlice(graph, output, source,
                                            {{direction, direction + 1, 1}, {0, batch, 1}, {0, spec.hidden_size, 1}}, shape, dtype));
  }
}

// Every call supplies a count established by its owner: one composed wrapper,
// or an exactly-one-dump Session/Accuracy check. JSON alone cannot count other
// partitions, and does not serialize static tensor bytes.
inline void AssertLSTMGraph(const nlohmann::json& json, const LSTMSpec& spec, size_t partition_count,
                            const std::vector<QuantParams<uint8_t>>& output_params = {}) {
  SCOPED_TRACE(spec.name);
  ASSERT_EQ(partition_count, 1u);
  ASSERT_EQ(spec.layout, 0);
  const auto& graph = json.at("graph");
  const auto& tensors = graph.at("tensors");
  const bool qdq = spec.kind == LSTMDataKind::QDQU8;
  const Qnn_DataType_t dtype = spec.kind == LSTMDataKind::Fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
  const int64_t seq = spec.inputs[0].shape[0];
  const int64_t batch = spec.inputs[0].shape[1];
  const int64_t input_size = spec.inputs[0].shape[2];
  const int64_t hidden = spec.hidden_size;
  const int64_t directions = spec.inputs[1].shape[0];
  const size_t present_outputs = MakeLSTMOutputNames(spec).size();
  const size_t present_inputs = static_cast<size_t>(std::count_if(spec.inputs.begin(), spec.inputs.end(),
                                                                  [](const auto& value) { return value.present; }));
  const size_t dynamic_inputs = MakeLSTMInputNames(spec).size();
  const auto input_name = [&](size_t i) -> std::string {
    return qdq ? std::string("qdq_") + kLSTMInputNames[i] + "_dq_out" : kLSTMInputNames[i];
  };

  // Assert every edge has a declared tensor and every computed input has one
  // producer. Null and initializer tensors have no producer by definition.
  std::unordered_map<std::string, const nlohmann::json*> producers;
  for (const auto& node : graph.at("nodes")) {
    EXPECT_EQ(node.at("package"), "qti.aisw");
    for (const auto& output : node.at("output_names")) {
      const auto name = output.get<std::string>();
      ASSERT_TRUE(tensors.contains(name)) << name;
      ASSERT_TRUE(producers.emplace(name, &node).second) << name;
    }
  }
  for (const auto& node : graph.at("nodes")) {
    for (const auto& input : node.at("input_names")) {
      const auto name = input.get<std::string>();
      ASSERT_TRUE(tensors.contains(name)) << name;
      if (tensors.at(name).at("type") == QNN_TENSOR_TYPE_NATIVE) {
        ASSERT_TRUE(producers.count(name)) << "Missing producer of " << name;
      }
    }
  }

  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    if (!spec.inputs[i].present) continue;
    const auto& input = spec.inputs[i];
    const std::string original = kLSTMInputNames[i];
    ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, input_name(i), input.shape, dtype));
    if (!qdq) {
      EXPECT_EQ(tensors.at(original).at("type"), input.initializer ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE);
      EXPECT_EQ(GetLSTMProducer(graph, original), nullptr);
      continue;
    }

    // Independent Q/DQ nodes are the production Session path: LSTM is not
    // registered in the QDQ selector. Initializer Quantize nodes constant-fold.
    const auto params = GetTestInputQuantParams<uint8_t>(MakeLSTMInput(input));
    const std::string quantized = "qdq_" + original + "_q_out";
    ASSERT_NO_FATAL_FAILURE(AssertLSTMQuantTensor(tensors, quantized, input.shape, params));
    EXPECT_EQ(tensors.at(quantized).at("type"), input.initializer ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_NATIVE);
    const auto* dq = GetLSTMProducer(graph, input_name(i));
    ASSERT_NE(dq, nullptr);
    ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*dq, "Dequantize", {quantized}, {input_name(i)}));
    const auto* quant = GetLSTMProducer(graph, quantized);
    if (input.initializer) {
      EXPECT_EQ(quant, nullptr);
      EXPECT_FALSE(tensors.contains(original));
    } else {
      ASSERT_NE(quant, nullptr);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*quant, "Quantize", {original}, {quantized}));
      ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, original, input.shape, QNN_DATATYPE_FLOAT_32));
      EXPECT_EQ(tensors.at(original).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    }
  }

  const auto lstms = GetLSTMNodes(graph, "Lstm");
  ASSERT_EQ(lstms.size(), static_cast<size_t>(directions * (spec.monolithic ? 1 : seq)));
  std::vector<std::array<std::string, 3>> direction_outputs;
  for (int64_t d = 0; d < directions; ++d) {
    const int64_t direction = directions == 2 ? d : (std::string(spec.direction) == "reverse" ? 1 : 0);
    const int64_t direction_index = directions == 2 ? d : 0;
    std::vector<const nlohmann::json*> cells(static_cast<size_t>(spec.monolithic ? 1 : seq), nullptr);
    for (const auto* cell : lstms) {
      if (GetLSTMScalar(*cell, "direction") != direction) continue;
      const auto& inputs = cell->at("input_names");
      ASSERT_EQ(inputs.size(), spec.monolithic ? 25u : 24u);
      ASSERT_EQ(cell->at("output_names").size(), 3u);
      ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*cell, "time_major", spec.monolithic ? 1 : 0));
      for (const auto* parameter : {"cell_clip_threshold", "output_clip_threshold", "input_gate_qscale",
                                    "forget_gate_qscale", "cell_gate_qscale", "output_gate_qscale",
                                    "hidden_state_offset", "hidden_state_qscale"}) {
        ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*cell, parameter, 0.0));
      }
      int64_t timestep = 0;
      if (spec.monolithic) {
        EXPECT_EQ(inputs[0], input_name(0));
      } else {
        const auto* x_slice = GetLSTMProducer(graph, inputs[0].get<std::string>());
        ASSERT_NE(x_slice, nullptr);
        ASSERT_EQ(x_slice->at("type"), "StridedSlice");
        const auto& ranges = x_slice->at("tensor_params").at("ranges");
        ASSERT_EQ(ranges.size(), 1u);
        timestep = ranges.cbegin().value().at("data")[0][0].get<int64_t>();
        ASSERT_GE(timestep, 0);
        ASSERT_LT(timestep, seq);
        ASSERT_NO_FATAL_FAILURE(AssertLSTMSlice(graph, inputs[0].get<std::string>(), input_name(0),
                                                {{timestep, timestep + 1, 1}, {0, batch, 1}, {0, input_size, 1}},
                                                {batch, input_size}, dtype));
      }
      ASSERT_EQ(cells[static_cast<size_t>(timestep)], nullptr);
      cells[static_cast<size_t>(timestep)] = cell;

      // QNN [forget,cell,output,input] selects ONNX [2,3,1,0].
      const std::array<size_t, 4> w_slots{1, 2, 3, 16};
      const std::array<size_t, 4> r_slots{4, 5, 6, 17};
      const std::array<size_t, 4> b_slots{7, 8, 9, 21};
      const std::array<int64_t, 4> gates{2, 3, 1, 0};
      for (size_t g = 0; g < gates.size(); ++g) {
        const auto start = gates[g] * hidden;
        ASSERT_NO_FATAL_FAILURE(AssertLSTMSlice(graph, inputs[w_slots[g]].get<std::string>(), input_name(1),
                                                {{direction_index, direction_index + 1, 1}, {start, start + hidden, 1}, {0, input_size, 1}}, {hidden, input_size}, dtype));
        ASSERT_NO_FATAL_FAILURE(AssertLSTMSlice(graph, inputs[r_slots[g]].get<std::string>(), input_name(2),
                                                {{direction_index, direction_index + 1, 1}, {start, start + hidden, 1}, {0, hidden, 1}}, {hidden, hidden}, dtype));
        const auto bias = inputs[b_slots[g]].get<std::string>();
        ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, bias, {hidden}, dtype));
        if (spec.inputs[3].present) {
          const auto* add = GetLSTMProducer(graph, bias);
          ASSERT_NE(add, nullptr);
          ASSERT_EQ(add->at("type"), "ElementWiseBinary");
          ASSERT_EQ(add->at("input_names").size(), 2u);
          ASSERT_EQ(add->at("output_names"), nlohmann::json(std::vector<std::string>{bias}));
          ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*add, "operation", QNN_OP_ELEMENT_WISE_BINARY_OPERATION_ADD));
          for (size_t half = 0; half < 2; ++half) {
            const auto begin = start + static_cast<int64_t>(half) * 4 * hidden;
            ASSERT_NO_FATAL_FAILURE(AssertLSTMSlice(graph, add->at("input_names")[half].get<std::string>(), input_name(3),
                                                    {{direction_index, direction_index + 1, 1}, {begin, begin + hidden, 1}},
                                                    {hidden}, dtype));
          }
        } else {
          EXPECT_EQ(tensors.at(bias).at("type"), QNN_TENSOR_TYPE_STATIC);
          EXPECT_EQ(GetLSTMProducer(graph, bias), nullptr);
          EXPECT_EQ(inputs[b_slots[0]], inputs[b_slots[g]]);
        }
      }

      const auto null_name = inputs[12].get<std::string>();
      ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, null_name, {0}, QNN_DATATYPE_FLOAT_32));
      EXPECT_EQ(tensors.at(null_name).at("type"), QNN_TENSOR_TYPE_NULL);
      for (size_t slot : {12u, 13u, 14u, 15u, 22u, 23u}) {
        EXPECT_EQ(inputs[slot], null_name);
      }
      if (spec.monolithic) {
        EXPECT_EQ(inputs[24], null_name);
      }
      const std::array<int64_t, 3> p_gates{0, 2, 1};
      for (size_t p = 0; p < p_gates.size(); ++p) {
        if (!spec.inputs[7].present) {
          EXPECT_EQ(inputs[18 + p], null_name);
        } else {
          const auto begin = p_gates[p] * hidden;
          ASSERT_NO_FATAL_FAILURE(AssertLSTMSlice(graph, inputs[18 + p].get<std::string>(), input_name(7),
                                                  {{direction_index, direction_index + 1, 1}, {begin, begin + hidden, 1}},
                                                  {hidden}, dtype));
        }
      }
      for (size_t o = 0; o < 3; ++o) {
        const auto shape = spec.monolithic && o == 0 ? std::vector<int64_t>{seq, batch, hidden}
                                                     : std::vector<int64_t>{batch, hidden};
        const auto name = cell->at("output_names")[o].get<std::string>();
        ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, name, shape, dtype));
        EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_NATIVE);
      }
    }
    for (const auto* cell : cells) {
      ASSERT_NE(cell, nullptr);
    }
    const size_t first = spec.monolithic || direction == 0 ? 0 : static_cast<size_t>(seq - 1);
    ASSERT_NO_FATAL_FAILURE(AssertLSTMInitialState(graph, cells[first]->at("input_names")[10].get<std::string>(),
                                                   spec, 5, direction_index, dtype));
    ASSERT_NO_FATAL_FAILURE(AssertLSTMInitialState(graph, cells[first]->at("input_names")[11].get<std::string>(),
                                                   spec, 6, direction_index, dtype));
    if (!spec.monolithic) {
      for (int64_t step = 1; step < seq; ++step) {
        const auto current = static_cast<size_t>(direction == 0 ? step : seq - 1 - step);
        const auto previous = static_cast<size_t>(direction == 0 ? step - 1 : seq - step);
        EXPECT_EQ(cells[current]->at("input_names")[10], cells[previous]->at("output_names")[2]);
        EXPECT_EQ(cells[current]->at("input_names")[11], cells[previous]->at("output_names")[1]);
      }
    }
    const size_t last = spec.monolithic || direction == 1 ? 0 : static_cast<size_t>(seq - 1);
    std::array<std::string, 3> sources{
        cells[last]->at("output_names")[0].get<std::string>(),
        cells[last]->at("output_names")[2].get<std::string>(),
        cells[last]->at("output_names")[1].get<std::string>()};
    if (!spec.monolithic) {
      std::vector<std::string> chronological;
      for (const auto* cell : cells) chronological.push_back(cell->at("output_names")[2].get<std::string>());
      const nlohmann::json* pack = nullptr;
      for (const auto* node : GetLSTMNodes(graph, "Pack")) {
        if (node->at("input_names") != nlohmann::json(chronological)) continue;
        ASSERT_EQ(pack, nullptr);
        pack = node;
      }
      ASSERT_NE(pack, nullptr);
      ASSERT_EQ(pack->at("output_names").size(), 1u);
      ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*pack, "axis", 0));
      sources[0] = pack->at("output_names")[0].get<std::string>();
      ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, sources[0], {seq, batch, hidden}, dtype));
      EXPECT_EQ(tensors.at(sources[0]).at("type"), QNN_TENSOR_TYPE_NATIVE);
    }

    std::array<std::string, 3> reshaped;
    for (size_t o = 0; o < 3; ++o) {
      const nlohmann::json* reshape = nullptr;
      for (const auto* node : GetLSTMNodes(graph, "Reshape")) {
        if (node->at("input_names") != nlohmann::json(std::vector<std::string>{sources[o]})) continue;
        ASSERT_EQ(reshape, nullptr);
        reshape = node;
      }
      if (!spec.outputs[o]) {
        EXPECT_EQ(reshape, nullptr);
        continue;
      }
      ASSERT_NE(reshape, nullptr);
      ASSERT_EQ(reshape->at("output_names").size(), 1u);
      reshaped[o] = reshape->at("output_names")[0].get<std::string>();
      const auto shape = o == 0 ? std::vector<int64_t>{seq, 1, batch, hidden}
                                : std::vector<int64_t>{1, batch, hidden};
      ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, reshaped[o], shape, dtype));
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphQuantParamsEqual(tensors.at(sources[o]), tensors.at(reshaped[o])));
    }
    direction_outputs.push_back(std::move(reshaped));
  }

  size_t output_index = 0;
  if (qdq) {
    ASSERT_EQ(output_params.size(), present_outputs);
  }
  for (size_t o = 0; o < 3; ++o) {
    const std::string original = kLSTMOutputNames[o];
    const std::string output = qdq ? "lstm_" + original : original;
    if (!spec.outputs[o]) {
      EXPECT_FALSE(tensors.contains(output));
      EXPECT_FALSE(tensors.contains("qdq_" + original + "_q_out"));
      EXPECT_FALSE(tensors.contains("qdq_" + original + "_dq_out"));
      continue;
    }
    const auto shape = MakeLSTMOutputShape(spec, o);
    ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, output, shape, dtype));
    EXPECT_EQ(tensors.at(output).at("type"), qdq ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ);
    if (directions == 2) {
      const auto* concat = GetLSTMProducer(graph, output);
      ASSERT_NE(concat, nullptr);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*concat, "Concat",
                                                 {direction_outputs[0][o], direction_outputs[1][o]}, {output}));
      ASSERT_NO_FATAL_FAILURE(AssertLSTMScalar(*concat, "axis", o == 0 ? 1 : 0));
    } else {
      EXPECT_EQ(direction_outputs[0][o], output);
    }
    if (qdq) {
      const std::string quantized = "qdq_" + original + "_q_out";
      const std::string dequantized = "qdq_" + original + "_dq_out";
      const auto* quant = GetLSTMProducer(graph, quantized);
      const auto* dequant = GetLSTMProducer(graph, dequantized);
      ASSERT_NE(quant, nullptr);
      ASSERT_NE(dequant, nullptr);
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*quant, "Quantize", {output}, {quantized}));
      ASSERT_NO_FATAL_FAILURE(AssertQnnGraphNode(*dequant, "Dequantize", {quantized}, {dequantized}));
      ASSERT_NO_FATAL_FAILURE(AssertLSTMQuantTensor(tensors, quantized, shape, output_params[output_index]));
      EXPECT_EQ(tensors.at(quantized).at("type"), QNN_TENSOR_TYPE_NATIVE);
      ASSERT_NO_FATAL_FAILURE(AssertLSTMFloatTensor(tensors, dequantized, shape, QNN_DATATYPE_FLOAT_32));
      EXPECT_EQ(tensors.at(dequantized).at("type"), QNN_TENSOR_TYPE_APP_READ);
    }
    ++output_index;
  }

  // Exact emitted-node counts prohibit duplicate gate/default/output paths and
  // retain private mandatory LSTM/Pack outputs when public outputs are absent.
  const size_t direction_count = static_cast<size_t>(directions);
  const size_t initial_states = static_cast<size_t>(spec.inputs[5].present) + static_cast<size_t>(spec.inputs[6].present);
  const size_t slices_per_direction = 8u + (spec.inputs[3].present ? 8u : 0u) +
                                      (spec.inputs[7].present ? 3u : 0u) +
                                      (directions == 2 ? initial_states : 0u) +
                                      (spec.monolithic ? 0u : static_cast<size_t>(seq));
  const size_t reshapes = direction_count * present_outputs + (directions == 1 ? initial_states : 0u);
  const size_t slices = direction_count * slices_per_direction;
  const size_t adds = spec.inputs[3].present ? direction_count * 4u : 0u;
  const size_t packs = spec.monolithic ? 0u : direction_count;
  const size_t concats = directions == 2 ? present_outputs : 0u;
  const size_t quantizes = qdq ? dynamic_inputs + present_outputs : 0u;
  const size_t dequantizes = qdq ? present_inputs + present_outputs : 0u;
  EXPECT_EQ(GetLSTMNodes(graph, "StridedSlice").size(), slices);
  EXPECT_EQ(GetLSTMNodes(graph, "Reshape").size(), reshapes);
  EXPECT_EQ(GetLSTMNodes(graph, "ElementWiseBinary").size(), adds);
  EXPECT_EQ(GetLSTMNodes(graph, "Pack").size(), packs);
  EXPECT_EQ(GetLSTMNodes(graph, "Concat").size(), concats);
  EXPECT_EQ(GetLSTMNodes(graph, "Quantize").size(), quantizes);
  EXPECT_EQ(GetLSTMNodes(graph, "Dequantize").size(), dequantizes);
  EXPECT_EQ(graph.at("nodes").size(), lstms.size() + slices + reshapes + adds + packs + concats + quantizes + dequantizes);
  size_t app_reads = 0;
  size_t app_writes = 0;
  for (const auto& tensor : tensors) {
    if (tensor.at("type") == QNN_TENSOR_TYPE_APP_READ) ++app_reads;
    if (tensor.at("type") == QNN_TENSOR_TYPE_APP_WRITE) ++app_writes;
  }
  EXPECT_EQ(app_reads, present_outputs);
  EXPECT_EQ(app_writes, dynamic_inputs);
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {

// The registry is TU-local. Adapt bytes from a completely constructed real
// model instead of independently reseeding initializer generation. The caller
// keeps this ModelTestBuilder alive until after the mock node is destroyed.
inline void InitializeLSTMInitializers(const ModelTestBuilder& model) {
  g_mock_init_reg.clear();
  for (const auto& tensor : model.model_.graph().initializer()) {
    MockInitSpec spec;
    spec.elem_type = static_cast<ONNXTensorElementDataType>(tensor.data_type());
    spec.dims.assign(tensor.dims().begin(), tensor.dims().end());
    spec.raw_bytes.assign(tensor.raw_data().begin(), tensor.raw_data().end());
    g_mock_init_reg.Add(tensor.name(), std::move(spec));
  }
}

// Real model creation must finish before this installs MakeMockNodeUnit's
// process-global API override. Only plain FP32/FP16 models use this adapter;
// QDQ LSTM has no production selector and must go through a real Session.
inline MockNodeUnit MakeLSTMNode(const ModelTestBuilder& model, const LSTMSpec& spec,
                                 ONNXTensorElementDataType dtype,
                                 std::vector<FakeOpAttr> additional_attrs = {}) {
  if (spec.kind == LSTMDataKind::QDQU8) {
    throw std::invalid_argument("QDQ LSTM requires Session partitioning");
  }
  InitializeLSTMInitializers(model);
  std::vector<OrtNodeUnitIODef> inputs;
  std::vector<OrtNodeUnitIODef> outputs;
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    inputs.push_back(MakeMockIODef(spec.inputs[i].present ? kLSTMInputNames[i] : "", dtype,
                                   spec.inputs[i].shape));
  }
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    outputs.push_back(MakeMockIODef(spec.outputs[i] ? kLSTMOutputNames[i] : "", dtype,
                                    MakeLSTMOutputShape(spec, i)));
  }
  std::vector<FakeOpAttr> attrs{
      FakeOpAttr::MakeString("direction", spec.direction),
      FakeOpAttr::MakeInt64("hidden_size", spec.hidden_size),
      FakeOpAttr::MakeInt64("layout", spec.layout)};
  for (auto& attr : additional_attrs) attrs.push_back(std::move(attr));
  return MakeMockNodeUnit("LSTM", std::move(inputs), std::move(outputs), "lstm", "", spec.opset, 0,
                          std::move(attrs));
}

// JSON records STATIC metadata but omits tensor bytes. Direct Component and
// FP16 Snapshot owners inspect the actual wrapper buffers for that contract.
inline void AssertLSTMInitializerBuffers(const qnn::QnnModelWrapper& wrapper, const ModelTestBuilder& model) {
  const auto& tensors = wrapper.GetModelTensorsMap();
  for (const auto& initializer : model.model_.graph().initializer()) {
    const auto tensor = tensors.find(initializer.name());
    ASSERT_NE(tensor, tensors.end()) << initializer.name();
    EXPECT_EQ(tensor->second.GetTensorType(), QNN_TENSOR_TYPE_STATIC);
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor->second.GetQnnTensor());
    const auto& expected = initializer.raw_data();
    ASSERT_EQ(buffer.dataSize, expected.size());
    ASSERT_NE(buffer.data, nullptr);
    const auto* bytes = static_cast<const uint8_t*>(buffer.data);
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(bytes[i], static_cast<uint8_t>(expected[i])) << initializer.name() << " byte " << i;
    }
  }
}

inline void AssertLSTMDefaultBuffers(const qnn::QnnModelWrapper& wrapper, const nlohmann::json& json,
                                     const LSTMSpec& spec) {
  const auto& tensors = wrapper.GetModelTensorsMap();
  const auto& graph = json.at("graph");
  const Qnn_DataType_t dtype = spec.kind == LSTMDataKind::Fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
  const auto batch = static_cast<uint32_t>(spec.inputs[0].shape[1]);
  const auto hidden = static_cast<uint32_t>(spec.hidden_size);
  std::unordered_map<std::string, std::vector<uint32_t>> defaults;
  for (const auto* cell : GetLSTMNodes(graph, "Lstm")) {
    const auto& inputs = cell->at("input_names");
    if (!spec.inputs[3].present) {
      for (size_t slot : {7u, 8u, 9u, 21u}) defaults.emplace(inputs[slot].get<std::string>(), std::vector<uint32_t>{hidden});
    }
    for (size_t input : {5u, 6u}) {
      if (spec.inputs[input].present) continue;
      const auto name = inputs[input + 5].get<std::string>();
      // Subsequent unrolled cells consume previous outputs. Only the first
      // cell's connected STATIC tensor is a synthesized initial-state default.
      const auto tensor = tensors.find(name);
      ASSERT_NE(tensor, tensors.end());
      if (tensor->second.GetTensorType() == QNN_TENSOR_TYPE_STATIC) {
        defaults.emplace(name, std::vector<uint32_t>{batch, hidden});
      }
    }
  }
  const size_t defaults_per_direction = static_cast<size_t>(!spec.inputs[3].present) +
                                        static_cast<size_t>(!spec.inputs[5].present) +
                                        static_cast<size_t>(!spec.inputs[6].present);
  ASSERT_EQ(defaults.size(), defaults_per_direction * static_cast<size_t>(spec.inputs[1].shape[0]));
  for (const auto& [name, shape] : defaults) {
    const auto tensor = tensors.find(name);
    ASSERT_NE(tensor, tensors.end());
    EXPECT_EQ(tensor->second.GetTensorType(), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(tensor->second.GetTensorDataType(), dtype);
    EXPECT_EQ(tensor->second.GetTensorDims(), shape);
    const auto& qnn_tensor = tensor->second.GetQnnTensor();
    EXPECT_EQ(qnn::GetQnnTensorQParams(qnn_tensor).encodingDefinition, QNN_DEFINITION_UNDEFINED);
    const auto& buffer = qnn::GetQnnTensorClientBuf(qnn_tensor);
    size_t elements = 1;
    for (auto dim : shape) elements *= dim;
    ASSERT_EQ(buffer.dataSize, elements * qnn::utils::GetElementSizeByType(dtype));
    ASSERT_NE(buffer.data, nullptr);
    const auto* bytes = static_cast<const uint8_t*>(buffer.data);
    for (size_t i = 0; i < buffer.dataSize; ++i) {
      EXPECT_EQ(bytes[i], 0u) << name << " byte " << i;
    }
  }
}

}  // namespace
#endif

}  // namespace onnxruntime::test
