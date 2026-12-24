// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <fstream>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_lstm/statefullstm_specs.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#endif

namespace onnxruntime::test {

inline std::vector<const nlohmann::json*> GetStatefulLstmNodes(const nlohmann::json& json,
                                                               const std::string& type) {
  std::vector<const nlohmann::json*> result;
  for (const auto& node : json.at("graph").at("nodes")) {
    if (node.at("type") == type) result.push_back(&node);
  }
  return result;
}

inline const nlohmann::json* GetStatefulLstmProducer(const nlohmann::json& json,
                                                     const std::string& name) {
  const nlohmann::json* result = nullptr;
  for (const auto& node : json.at("graph").at("nodes")) {
    for (const auto& output : node.at("output_names")) {
      if (output == name) {
        EXPECT_EQ(result, nullptr) << "Multiple producers for " << name;
        result = &node;
      }
    }
  }
  return result;
}

inline void AssertStatefulLstmSlice(const nlohmann::json& json, const std::string& output,
                                    const std::string& input, const nlohmann::json& ranges,
                                    const std::vector<int64_t>& shape, uint32_t dtype) {
  const auto* slice = GetStatefulLstmProducer(json, output);
  ASSERT_NE(slice, nullptr) << output;
  AssertQnnGraphNode(*slice, "StridedSlice", {input}, {output});
  const auto& params = slice->at("tensor_params").at("ranges");
  ASSERT_EQ(params.size(), 1u);
  EXPECT_EQ(params.begin().value().at("data"), ranges);
  EXPECT_EQ(params.begin().value().at("dims"), (nlohmann::json{ranges.size(), 3}));
  EXPECT_EQ(slice->at("scalar_params").at("shrink_axes"),
            (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), 1}}));
  for (const char* mask : {"begin_mask", "end_mask", "new_axes_mask"}) {
    EXPECT_EQ(slice->at("scalar_params").at(mask),
              (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), 0}}));
  }
  AssertQnnGraphTensor(json.at("graph").at("tensors").at(output), shape, dtype);
}

inline void AssertStatefulLstmStaticTensor(const nlohmann::json& json, const std::string& name,
                                           const std::vector<int64_t>& shape, uint32_t dtype) {
  const auto& tensor = json.at("graph").at("tensors").at(name);
  AssertQnnGraphTensor(tensor, shape, dtype);
  EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(GetStatefulLstmProducer(json, name), nullptr);
  EXPECT_EQ(tensor.at("params_count"),
            std::to_string(std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{})));
}

// The actual session dump preserves identity/type/shape, but not STATIC bytes.
// Direct wrapper owners additionally use the overload below to inspect the bytes.
inline void AssertStatefulLstmResetInput(const nlohmann::json& json, const StatefulLstmSpec& spec,
                                         const nlohmann::json& lstm) {
  ASSERT_EQ(lstm.at("input_names").size(), 25u);
  const auto reset = lstm.at("input_names").at(24).get<std::string>();
  if (spec.has_reset) {
    EXPECT_EQ(reset, "slstm_reset");
    const auto& tensor = json.at("graph").at("tensors").at(reset);
    AssertQnnGraphTensor(tensor, {1}, QNN_DATATYPE_BOOL_8);
    EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(GetStatefulLstmProducer(json, reset), nullptr);
  } else {
    AssertStatefulLstmStaticTensor(json, reset, {1}, QNN_DATATYPE_BOOL_8);
  }
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
inline void AssertStatefulLstmStaticZeros(qnn::QnnModelWrapper& wrapper) {
  for (const auto& tensor : wrapper.GetQnnJSONGraph().at("graph").at("tensors").items()) {
    if (tensor.value().at("type") != QNN_TENSOR_TYPE_STATIC) continue;
    const auto& native = wrapper.GetQnnTensorWrapper(tensor.key()).GetQnnTensor();
    const auto& buffer = qnn::GetQnnTensorClientBuf(native);
    ASSERT_NE(buffer.data, nullptr) << tensor.key();
    ASSERT_GT(buffer.dataSize, 0u) << tensor.key();
    const auto* bytes = static_cast<const uint8_t*>(buffer.data);
    EXPECT_TRUE(std::all_of(bytes, bytes + buffer.dataSize, [](uint8_t value) { return value == 0; }))
        << tensor.key();
  }
}
#endif

inline void AssertStatefulLstmGraph(const nlohmann::json& json, const StatefulLstmSpec& spec,
                                    const std::array<std::string, 8>& inputs = kStatefulLstmInputNames,
                                    const std::array<std::string, 3>& outputs = kStatefulLstmOutputNames,
                                    bool allow_other_lstm = false,
                                    Qnn_TensorType_t external_output_type = QNN_TENSOR_TYPE_APP_READ) {
  const auto& tensors = json.at("graph").at("tensors");
  auto nodes = GetStatefulLstmNodes(json, "Lstm");
  if (allow_other_lstm) {
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [&](const auto* node) {
                  return node->at("input_names").at(0) != inputs[0];
                }),
                nodes.end());
  }
  const bool bidirectional = std::string(spec.direction) == "bidirectional";
  ASSERT_EQ(nodes.size(), bidirectional ? 2u : 1u);
  EXPECT_TRUE(GetStatefulLstmNodes(json, "Pack").empty());
  const uint32_t dtype = spec.kind == StatefulLstmDataKind::Fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
  for (size_t input = 0; input < inputs.size(); ++input) {
    if (!spec.input_shapes[input].empty()) AssertQnnGraphTensor(tensors.at(inputs[input]), spec.input_shapes[input], dtype);
  }
  const int64_t seq = spec.input_shapes[0][0], batch = spec.input_shapes[0][1], width = spec.input_shapes[0][2];
  constexpr int64_t hidden = 4;
  std::array<const nlohmann::json*, 2> directions{};
  for (const auto* lstm : nodes) {
    const auto direction = lstm->at("scalar_params").at("direction").at(std::to_string(QNN_DATATYPE_UINT_32)).get<uint32_t>();
    ASSERT_TRUE(direction == QNN_OP_LSTM_DIRECTION_FORWARD || direction == QNN_OP_LSTM_DIRECTION_REVERSE);
    const size_t d = direction == QNN_OP_LSTM_DIRECTION_FORWARD ? 0 : 1;
    EXPECT_EQ(directions[d], nullptr);
    directions[d] = lstm;
    if (!bidirectional) {
      EXPECT_EQ(d, 0u);
    }
    EXPECT_EQ(lstm->at("scalar_params").at("time_major"),
              (nlohmann::json{{std::to_string(QNN_DATATYPE_BOOL_8), 1}}));
    ASSERT_EQ(lstm->at("input_names").size(), 25u);
    ASSERT_EQ(lstm->at("output_names").size(), 3u);
    EXPECT_EQ(lstm->at("input_names").at(0), inputs[0]);
    AssertQnnGraphTensor(tensors.at(inputs[0]), spec.input_shapes[0], dtype);
    // Exact IFCO source gate slices and their QNN input positions.
    const std::array<int64_t, 4> gates{2, 3, 1, 0};
    const std::array<size_t, 4> wslots{1, 2, 3, 16}, rslots{4, 5, 6, 17}, bslots{7, 8, 9, 21};
    for (size_t g = 0; g < gates.size(); ++g) {
      const auto weight = lstm->at("input_names").at(wslots[g]).get<std::string>();
      const auto recurrent = lstm->at("input_names").at(rslots[g]).get<std::string>();
      AssertStatefulLstmSlice(json, weight, inputs[1],
                              {{d, d + 1, 1}, {gates[g] * hidden, (gates[g] + 1) * hidden, 1}, {0, width, 1}},
                              {hidden, width}, dtype);
      AssertStatefulLstmSlice(json, recurrent, inputs[2],
                              {{d, d + 1, 1}, {gates[g] * hidden, (gates[g] + 1) * hidden, 1}, {0, hidden, 1}},
                              {hidden, hidden}, dtype);
      const auto bias = lstm->at("input_names").at(bslots[g]).get<std::string>();
      if (spec.input_shapes[3].empty()) {
        AssertStatefulLstmStaticTensor(json, bias, {hidden}, dtype);
      } else {
        const auto* add = GetStatefulLstmProducer(json, bias);
        ASSERT_NE(add, nullptr);
        EXPECT_EQ(add->at("type"), "ElementWiseBinary");
        AssertQnnGraphTensor(tensors.at(bias), {hidden}, dtype);
        EXPECT_EQ(add->at("scalar_params").at("operation"),
                  (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), QNN_OP_ELEMENT_WISE_BINARY_OPERATION_ADD}}));
        ASSERT_EQ(add->at("input_names").size(), 2u);
        for (size_t half = 0; half < 2; ++half) {
          const int64_t gate = gates[g] + static_cast<int64_t>(half) * 4;
          AssertStatefulLstmSlice(json, add->at("input_names").at(half).get<std::string>(), inputs[3],
                                  {{d, d + 1, 1}, {gate * hidden, (gate + 1) * hidden, 1}}, {hidden}, dtype);
        }
      }
    }
    // Supplied initial h/c retain source identity; absent h/c are static zeros.
    for (size_t state = 0; state < 2; ++state) {
      const auto name = lstm->at("input_names").at(10 + state).get<std::string>();
      if (spec.input_shapes[5 + state].empty()) {
        AssertStatefulLstmStaticTensor(json, name, {batch, hidden}, dtype);
      } else if (bidirectional) {
        AssertStatefulLstmSlice(json, name, inputs[5 + state],
                                {{d, d + 1, 1}, {0, batch, 1}, {0, hidden, 1}}, {batch, hidden}, dtype);
      } else {
        const auto* reshape = GetStatefulLstmProducer(json, name);
        ASSERT_NE(reshape, nullptr);
        AssertQnnGraphNode(*reshape, "Reshape", {inputs[5 + state]}, {name});
        AssertQnnGraphTensor(tensors.at(name), {batch, hidden}, dtype);
      }
    }
    for (size_t slot : {size_t{18}, size_t{19}, size_t{20}}) {
      const auto& tensor = tensors.at(lstm->at("input_names").at(slot).get<std::string>());
      EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_NULL);
    }
    AssertStatefulLstmResetInput(json, spec, *lstm);
    for (size_t output = 0; output < 3; ++output) {
      const auto name = lstm->at("output_names").at(output).get<std::string>();
      AssertQnnGraphTensor(tensors.at(name), output == 0 ? std::vector<int64_t>{seq, batch, hidden} : std::vector<int64_t>{batch, hidden}, dtype);
      EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_NATIVE);
    }
  }
  ASSERT_NE(directions[0], nullptr);
  if (bidirectional) {
    ASSERT_NE(directions[1], nullptr);
  }
  const std::array<size_t, 3> output_map{0, 2, 1};
  size_t active_count = 0;
  for (size_t output = 0; output < 3; ++output) {
    if (!spec.active_outputs[output]) {
      EXPECT_FALSE(tensors.contains(outputs[output])) << outputs[output];
      EXPECT_EQ(GetStatefulLstmProducer(json, outputs[output]), nullptr);
      continue;
    }
    ++active_count;
    AssertQnnGraphTensor(tensors.at(outputs[output]), spec.output_shapes[output], dtype);
    EXPECT_EQ(tensors.at(outputs[output]).at("type"), external_output_type);
    const auto* final = GetStatefulLstmProducer(json, outputs[output]);
    ASSERT_NE(final, nullptr);
    if (bidirectional) {
      // bidirectional_connectivity: one join per active output and ordered producers.
      EXPECT_EQ(final->at("type"), "Concat");
      ASSERT_EQ(final->at("input_names").size(), 2u);
      EXPECT_EQ(final->at("scalar_params").at("axis"),
                (nlohmann::json{{std::to_string(QNN_DATATYPE_UINT_32), spec.output_shapes[output].size() - 3}}));
      for (size_t d = 0; d < 2; ++d) {
        const auto edge = final->at("input_names").at(d).get<std::string>();
        const auto* reshape = GetStatefulLstmProducer(json, edge);
        ASSERT_NE(reshape, nullptr);
        AssertQnnGraphNode(*reshape, "Reshape",
                           {directions[d]->at("output_names").at(output_map[output]).get<std::string>()}, {edge});
        auto shape = spec.output_shapes[output];
        shape[shape.size() - 3] = 1;
        AssertQnnGraphTensor(tensors.at(edge), shape, dtype);
      }
    } else {
      AssertQnnGraphNode(*final, "Reshape",
                         {directions[0]->at("output_names").at(output_map[output]).get<std::string>()}, {outputs[output]});
    }
  }
  EXPECT_EQ(GetStatefulLstmNodes(json, "Concat").size(), bidirectional ? active_count : 0u);
}

inline void AssertStatefulLstmQDQPair(const nlohmann::json& json, const std::string& input,
                                      const std::string& prefix, const std::vector<int64_t>& shape, bool u8) {
  const auto& tensors = json.at("graph").at("tensors");
  const float scale = u8 ? 2.0f / 255.0f : 2.0f / 65535.0f;
  const int32_t zp = u8 ? 127 : 32768;
  const auto dtype = u8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16;
  const auto qout = prefix + "_q_out", dqout = prefix + "_dq_out";
  const auto* q = GetStatefulLstmProducer(json, qout);
  const auto* dq = GetStatefulLstmProducer(json, dqout);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(dq, nullptr);
  AssertQnnGraphNode(*q, "Quantize", {input}, {qout});
  AssertQnnGraphNode(*dq, "Dequantize", {qout}, {dqout});
  AssertQnnGraphTensor(tensors.at(input), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(dqout), shape, QNN_DATATYPE_FLOAT_32);
  AssertQnnGraphTensor(tensors.at(qout), shape, dtype);
  EXPECT_EQ(tensors.at(qout).at("quant_params").at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(tensors.at(qout).at("quant_params").at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(tensors.at(qout).at("quant_params").at("scale_offset").at("offset"), -zp);
}

inline void AssertStatefulLstmQDQGraph(const nlohmann::json& json, const StatefulLstmSpec& spec) {
  ASSERT_TRUE(spec.kind == StatefulLstmDataKind::QDQU8 || spec.kind == StatefulLstmDataKind::QDQU16);
  std::array<std::string, 8> inputs = kStatefulLstmInputNames;
  std::array<std::string, 3> outputs = kStatefulLstmOutputNames;
  const bool u8 = spec.kind == StatefulLstmDataKind::QDQU8;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (spec.input_shapes[i].empty()) continue;
    const auto prefix = "qdq_" + inputs[i];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, inputs[i], prefix, spec.input_shapes[i], u8));
    inputs[i] = prefix + "_dq_out";
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (!spec.active_outputs[i]) continue;
    const auto inner = "lstm_" + outputs[i];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, inner, "qdq_" + outputs[i], spec.output_shapes[i], u8));
    outputs[i] = inner;
  }
  // These are the actual inner FLOAT outputs consumed by the output Quantize.
  // Standalone Component/Snapshot output roles remain APP_READ.
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(json, spec, inputs, outputs, false, QNN_TENSOR_TYPE_NATIVE));
}

inline void AssertStatefulLstmSharedMultiNodeGraph(const nlohmann::json& json) {
  const auto lstms = GetStatefulLstmNodes(json, "Lstm");
  ASSERT_EQ(lstms.size(), 2u);
  EXPECT_TRUE(GetStatefulLstmNodes(json, "Pack").empty());
  const auto& tensors = json.at("graph").at("tensors");
  const auto* shared = GetStatefulLstmProducer(json, "first_Y_h");
  ASSERT_NE(shared, nullptr);
  EXPECT_EQ(shared->at("type"), "Reshape");
  AssertQnnGraphTensor(tensors.at("first_Y_h"), {1, 1, 4}, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensors.at("first_Y_h").at("type"), QNN_TENSOR_TYPE_APP_READ);
  const nlohmann::json* first = nullptr;
  const nlohmann::json* second = nullptr;
  for (const auto* lstm : lstms) {
    ASSERT_EQ(lstm->at("input_names").size(), 25u);
    ASSERT_EQ(lstm->at("output_names").size(), 3u);
    if (lstm->at("input_names").at(0) == "first_Y_h") second = lstm;
    if (lstm->at("output_names").at(2) == shared->at("input_names").at(0)) first = lstm;
  }
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_NE(first, second);
  EXPECT_EQ(second->at("input_names").at(0), "first_Y_h");
  // Apply the same gate/output/reset oracles to both actual source nodes.
  // Selecting by the real X edge permits the second Lstm in this one partition.
  auto first_spec = kStatefulLstmSpecs[13];
  first_spec.has_reset = false;
  first_spec.input_count = 8;
  first_spec.active_outputs = {false, true, false};
  const std::array<std::string, 8> first_inputs{
      "qdq_first_X_dq_out", "qdq_first_W_dq_out", "qdq_first_R_dq_out", "", "", "", "", ""};
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(json, first_spec, first_inputs,
                                                  {"first_Y", "first_Y_h", "first_Y_c"}, true));
  for (size_t input = 0; input < 3; ++input) {
    const auto name = "first_" + kStatefulLstmInputNames[input];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, name, "qdq_" + name, first_spec.input_shapes[input], true));
  }
  auto second_spec = first_spec;
  second_spec.input_shapes[0] = {1, 1, 4};
  second_spec.input_shapes[1] = {1, 16, 4};
  second_spec.output_shapes[0] = {1, 1, 1, 4};
  const std::array<std::string, 8> second_inputs{
      "first_Y_h", "qdq_second_W_dq_out", "qdq_second_R_dq_out", "", "", "", "", ""};
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(json, second_spec, second_inputs,
                                                  {"second_Y", "second_Y_h", "second_Y_c"}, true));
  for (size_t input = 1; input < 3; ++input) {
    const auto name = "second_" + kStatefulLstmInputNames[input];
    ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmQDQPair(json, name, "qdq_" + name, second_spec.input_shapes[input], true));
  }
  const auto* second_output = GetStatefulLstmProducer(json, "second_Y_h");
  ASSERT_NE(second_output, nullptr);
  AssertQnnGraphNode(*second_output, "Reshape", {second->at("output_names").at(2).get<std::string>()}, {"second_Y_h"});
  AssertQnnGraphTensor(tensors.at("second_Y_h"), {1, 1, 4}, QNN_DATATYPE_FLOAT_32);
  for (const auto& node : json.at("graph").at("nodes")) {
    if (node.at("type") != "Quantize") continue;
    for (const auto& input : node.at("input_names")) {
      EXPECT_NE(input, "first_Y_h");
      EXPECT_NE(input, "second_Y_h");
      for (const auto* lstm : lstms) {
        for (const auto& output : lstm->at("output_names")) {
          EXPECT_NE(input, output);
        }
      }
    }
  }
}

inline void AssertStatefulLstmSessionGraph(const std::filesystem::path& directory,
                                           const StatefulLstmSpec& spec, bool multi_node = false) {
  std::vector<std::filesystem::path> dumps;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos)
      dumps.push_back(entry.path());
  }
  ASSERT_EQ(dumps.size(), 1u) << "One fully assigned QNN partition must produce one graph.";
  std::ifstream stream(dumps.front());
  ASSERT_TRUE(stream.good());
  nlohmann::json graph;
  stream >> graph;
  if (multi_node) {
    AssertStatefulLstmSharedMultiNodeGraph(graph);
  } else if (spec.kind == StatefulLstmDataKind::QDQU8 || spec.kind == StatefulLstmDataKind::QDQU16) {
    AssertStatefulLstmQDQGraph(graph, spec);
  } else {
    AssertStatefulLstmGraph(graph, spec);
  }
}

}  // namespace onnxruntime::test
