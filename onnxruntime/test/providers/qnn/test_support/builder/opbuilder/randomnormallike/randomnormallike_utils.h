// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "QnnTypes.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/randomnormallike/randomnormallike_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline int GetRandomNormalLikeOpset(const RandomNormalLikeSpec& spec) {
  return spec.output_quant == RandomNormalLikeQuantType::None ? 14 : 21;
}

inline Qnn_DataType_t GetRandomNormalLikeQuantDtype(RandomNormalLikeQuantType type) {
  switch (type) {
    case RandomNormalLikeQuantType::U16:
      return QNN_DATATYPE_UFIXED_POINT_16;
    case RandomNormalLikeQuantType::S8:
      return QNN_DATATYPE_SFIXED_POINT_8;
    default:
      return QNN_DATATYPE_UFIXED_POINT_8;
  }
}

inline int32_t GetRandomNormalLikeInputZeroPoint(RandomNormalLikeQuantType type) {
  return type == RandomNormalLikeQuantType::U16 ? 2000 : (type == RandomNormalLikeQuantType::S8 ? 0 : 12);
}

// Shape-only source inputs can be absent from QNN's node-input/output JSON.
// Check every effective feed at the model boundary shared by both tiers.
template <typename T>
inline void AssertRandomNormalLikeInput(const ModelTestBuilder& builder, const std::string& name,
                                        const std::vector<T>& expected, const std::vector<int64_t>& shape,
                                        ONNXTensorElementDataType dtype) {
  const auto& value = builder.feeds_.at(name);
  const auto info = value.GetTensorTypeAndShapeInfo();
  EXPECT_EQ(info.GetElementType(), dtype);
  EXPECT_EQ(info.GetShape(), shape);
  ASSERT_EQ(info.GetElementCount(), expected.size());
  const auto* actual = value.GetTensorData<T>();
  for (size_t i = 0; i < expected.size(); ++i) {
    if constexpr (std::is_same_v<T, Ort::Float16_t>) {
      EXPECT_EQ(actual[i].val, expected[i].val) << name << '[' << i << ']';
    } else {
      EXPECT_EQ(actual[i], expected[i]) << name << '[' << i << ']';
    }
  }
}

// Shared only by Session Snapshot and Accuracy; legacy retains its local builders.
inline void BuildRandomNormalLikeModel(ModelTestBuilder& builder, const RandomNormalLikeSpec& spec) {
  const bool qdq = spec.output_quant != RandomNormalLikeQuantType::None;
  const bool exposed = spec.output_use == RandomNormalLikeOutputUse::GraphOutput;
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs{MakeAttribute("mean", spec.mean), MakeAttribute("scale", spec.scale)};
  if (spec.has_seed) attrs.push_back(MakeAttribute("seed", 42.0f));
  if (spec.explicit_dtype) {
    attrs.push_back(MakeAttribute("dtype", static_cast<int64_t>(spec.output_fp16
                                                                    ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT16
                                                                    : ONNX_NAMESPACE::TensorProto_DataType_FLOAT)));
  }

  if (!qdq) {
    const TestInputDef<float> input(spec.shape, false, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    if (spec.input_fp16) {
      MakeTestInput<Ort::Float16_t>(builder, "input", ConvertToFP16InputDef(input));
      AssertRandomNormalLikeInput(builder, "input", ConvertToFP16InputDef(input).GetRawData(), spec.shape,
                                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    } else {
      MakeTestInput<float>(builder, "input", input);
      AssertRandomNormalLikeInput(builder, "input", input.GetRawData(), spec.shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    }
    builder.AddNode("RandomNormalLike", "RandomNormalLike", {"input"}, {"random_out"}, kOnnxDomain, attrs);
    std::string add_input = "input";
    if (spec.input_fp16 != spec.output_fp16) {
      add_input = "add_input";
      if (spec.output_fp16) {
        MakeTestInput<Ort::Float16_t>(builder, add_input, ConvertToFP16InputDef(input));
        AssertRandomNormalLikeInput(builder, add_input, ConvertToFP16InputDef(input).GetRawData(), spec.shape,
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
      } else {
        MakeTestInput<float>(builder, add_input, input);
        AssertRandomNormalLikeInput(builder, add_input, input.GetRawData(), spec.shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      }
    }
    builder.AddNode("Add", "Add", {add_input, "random_out"}, {"Y"});
    builder.MakeOutput("Y");
    if (exposed) {
      if (spec.output_fp16)
        builder.MakeOutput<Ort::Float16_t>("random_out", spec.shape);
      else
        builder.MakeOutput<float>("random_out", spec.shape);
    }
    return;
  }

  const size_t count = exposed ? 256 : 6;
  builder.MakeInput<float>("runtime_input", spec.shape, std::vector<float>(count, 1.0f));
  AssertRandomNormalLikeInput(builder, "runtime_input", std::vector<float>(count, 1.0f), spec.shape,
                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  std::string rnl_input = "runtime_input";
  if (spec.input_quant != RandomNormalLikeQuantType::None) {
    const auto zp = GetRandomNormalLikeInputZeroPoint(spec.input_quant);
    switch (spec.input_quant) {
      case RandomNormalLikeQuantType::U8:
        builder.MakeInput<uint8_t>("quant_input", spec.shape, std::vector<uint8_t>(count, static_cast<uint8_t>(zp)));
        AssertRandomNormalLikeInput(builder, "quant_input", std::vector<uint8_t>(count, static_cast<uint8_t>(zp)), spec.shape,
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
        builder.AddDequantizeLinearNode<uint8_t>("input_dq", "quant_input", 0.125f, static_cast<uint8_t>(zp), "shape_input");
        break;
      case RandomNormalLikeQuantType::U16:
        builder.MakeInput<uint16_t>("quant_input", spec.shape, std::vector<uint16_t>(count, static_cast<uint16_t>(zp)));
        AssertRandomNormalLikeInput(builder, "quant_input", std::vector<uint16_t>(count, static_cast<uint16_t>(zp)), spec.shape,
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
        builder.AddDequantizeLinearNode<uint16_t>("input_dq", "quant_input", 0.125f, static_cast<uint16_t>(zp), "shape_input");
        break;
      case RandomNormalLikeQuantType::S8:
        builder.MakeInput<int8_t>("quant_input", spec.shape, std::vector<int8_t>(count, static_cast<int8_t>(zp)));
        AssertRandomNormalLikeInput(builder, "quant_input", std::vector<int8_t>(count, static_cast<int8_t>(zp)), spec.shape,
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
        builder.AddDequantizeLinearNode<int8_t>("input_dq", "quant_input", 0.125f, static_cast<int8_t>(zp), "shape_input");
        break;
      default:
        break;
    }
    rnl_input = "shape_input";
  }
  builder.AddNode("RandomNormalLike", "RandomNormalLike", {rnl_input}, {"random_out"}, kOnnxDomain, attrs);
  switch (spec.output_quant) {
    case RandomNormalLikeQuantType::U8:
      builder.AddQuantizeLinearNode<uint8_t>("output_q", "random_out", spec.output_quant_scale,
                                             static_cast<uint8_t>(spec.output_zero_point), "quant_out");
      builder.AddDequantizeLinearNode<uint8_t>("output_dq", "quant_out", spec.output_quant_scale,
                                               static_cast<uint8_t>(spec.output_zero_point), "dequant_out");
      break;
    case RandomNormalLikeQuantType::U16:
      builder.AddQuantizeLinearNode<uint16_t>("output_q", "random_out", spec.output_quant_scale,
                                              static_cast<uint16_t>(spec.output_zero_point), "quant_out");
      builder.AddDequantizeLinearNode<uint16_t>("output_dq", "quant_out", spec.output_quant_scale,
                                                static_cast<uint16_t>(spec.output_zero_point), "dequant_out");
      break;
    case RandomNormalLikeQuantType::S8:
      builder.AddQuantizeLinearNode<int8_t>("output_q", "random_out", spec.output_quant_scale,
                                            static_cast<int8_t>(spec.output_zero_point), "quant_out");
      builder.AddDequantizeLinearNode<int8_t>("output_dq", "quant_out", spec.output_quant_scale,
                                              static_cast<int8_t>(spec.output_zero_point), "dequant_out");
      break;
    default:
      break;
  }
  builder.AddNode("Add", "Add", {"runtime_input", "dequant_out"}, {"Y"});
  builder.MakeOutput<float>("Y", spec.shape);
  // Preserve legacy output ordering as well as names and dtypes.
  switch (spec.output_quant) {
    case RandomNormalLikeQuantType::U8:
      builder.MakeOutput<uint8_t>("quant_out", spec.shape);
      break;
    case RandomNormalLikeQuantType::U16:
      builder.MakeOutput<uint16_t>("quant_out", spec.shape);
      break;
    case RandomNormalLikeQuantType::S8:
      builder.MakeOutput<int8_t>("quant_out", spec.shape);
      break;
    default:
      break;
  }
  if (exposed) {
    builder.MakeOutput<float>("random_out", spec.shape);
  } else if (spec.output_use == RandomNormalLikeOutputUse::FloatConsumer) {
    builder.AddNode("float_add", "Add", {"runtime_input", "random_out"}, {"float_sum"});
    builder.MakeOutput<float>("float_sum", spec.shape);
  } else if (spec.output_use == RandomNormalLikeOutputUse::TwoQuantizeConsumers) {
    builder.AddQuantizeLinearNode<uint16_t>("output_q2", "random_out", 0.0005f, uint16_t{10000}, "quant_out2");
    builder.MakeOutput<uint16_t>("quant_out2", spec.shape);
  }
}

inline void AssertRandomNormalLikeQuantization(const nlohmann::json& tensor, float scale, int32_t zero_point) {
  const auto& params = tensor.at("quant_params");
  EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
  EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(params.at("scale_offset").at("offset"), -zero_point);
}

inline void AssertRandomNormalLikeGraph(const nlohmann::json& root, const RandomNormalLikeSpec& spec) {
  const auto& graph = root.at("graph");
  const auto& tensors = graph.at("tensors");
  std::vector<nlohmann::json> generators, casts, quantizers, adds;
  size_t dequantizers = 0;
  for (const auto& node : graph.at("nodes")) {
    const auto type = node.at("type").get<std::string>();
    if (type == "RandomNormalLike") generators.push_back(node);
    if (type == "Cast") casts.push_back(node);
    if (type == "Quantize") quantizers.push_back(node);
    if (type == "ElementWiseAdd") adds.push_back(node);
    if (type == "Dequantize") ++dequantizers;
  }
  ASSERT_EQ(generators.size(), 1u);
  const bool qdq = spec.output_quant != RandomNormalLikeQuantType::None;
  const bool native_quant = qdq && spec.output_quant != RandomNormalLikeQuantType::S8 &&
                            spec.output_use == RandomNormalLikeOutputUse::QuantizedOnly;
  const bool needs_cast = !native_quant && !spec.output_fp16;
  ASSERT_EQ(casts.size(), needs_cast ? 1u : 0u);
  ASSERT_EQ(quantizers.size(), qdq && !native_quant
                                   ? (spec.output_use == RandomNormalLikeOutputUse::TwoQuantizeConsumers ? 2u : 1u)
                                   : 0u);
  if (!qdq) {
    EXPECT_EQ(dequantizers, 0u);
  }
  // QnnJSONGraph::AddOp serializes only QNN node inputs/outputs. The generator
  // consumes materialized shape/seed, not the original shape-only input.

  const auto& rnl = generators.front();
  const auto rnl_inputs = rnl.at("input_names").get<std::vector<std::string>>();
  ASSERT_EQ(rnl_inputs.size(), spec.has_seed ? 2u : 1u);
  const auto& shape_tensor = tensors.at(rnl_inputs[0]);
  AssertQnnGraphTensor(shape_tensor, {static_cast<int64_t>(spec.shape.size())}, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(shape_tensor.at("type"), QNN_TENSOR_TYPE_STATIC);
  if (spec.has_seed) {
    const auto& seed_tensor = tensors.at(rnl_inputs[1]);
    AssertQnnGraphTensor(seed_tensor, {1}, QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(seed_tensor.at("type"), QNN_TENSOR_TYPE_STATIC);
  }
  // Static tensor bytes are absent from QNN graph JSON; this boundary checks
  // the compiled signature. The exact seed and shape are supplied by the model.
  const auto scalar_key = std::to_string(QNN_DATATYPE_FLOAT_32);
  EXPECT_FLOAT_EQ(rnl.at("scalar_params").at("mean").at(scalar_key).get<float>(), spec.mean);
  EXPECT_FLOAT_EQ(rnl.at("scalar_params").at("scale").at(scalar_key).get<float>(), spec.scale);
  const auto rnl_outputs = rnl.at("output_names").get<std::vector<std::string>>();
  ASSERT_EQ(rnl_outputs.size(), 1u);
  const auto& rnl_tensor = tensors.at(rnl_outputs[0]);
  AssertQnnGraphTensor(rnl_tensor, spec.shape,
                       native_quant ? GetRandomNormalLikeQuantDtype(spec.output_quant) : QNN_DATATYPE_FLOAT_16);
  if (native_quant) {
    EXPECT_EQ(rnl_outputs[0], "quant_out");
    AssertRandomNormalLikeQuantization(rnl_tensor, spec.output_quant_scale, spec.output_zero_point);
  } else if (needs_cast) {
    AssertQnnGraphNode(casts.front(), "Cast", {rnl_outputs[0]}, {"random_out"});
    AssertQnnGraphTensor(tensors.at("random_out"), spec.shape, QNN_DATATYPE_FLOAT_32);
  } else {
    EXPECT_EQ(rnl_outputs[0], "random_out");
  }
  if (!native_quant && spec.output_use == RandomNormalLikeOutputUse::GraphOutput) {
    EXPECT_EQ(tensors.at("random_out").at("type"), QNN_TENSOR_TYPE_APP_READ);
  }

  std::set<std::string> quantizer_outputs;
  for (const auto& quantizer : quantizers) {
    const auto outputs = quantizer.at("output_names").get<std::vector<std::string>>();
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_TRUE(outputs[0] == "quant_out" ||
                (spec.output_use == RandomNormalLikeOutputUse::TwoQuantizeConsumers && outputs[0] == "quant_out2"));
    ASSERT_TRUE(quantizer_outputs.insert(outputs[0]).second) << "Duplicate Quantize producer for " << outputs[0];
    AssertQnnGraphNode(quantizer, "Quantize", {"random_out"}, outputs);
    const bool second = outputs[0] == "quant_out2";
    AssertQnnGraphTensor(tensors.at(outputs[0]), spec.shape,
                         second ? QNN_DATATYPE_UFIXED_POINT_16 : GetRandomNormalLikeQuantDtype(spec.output_quant));
    AssertRandomNormalLikeQuantization(tensors.at(outputs[0]), second ? 0.0005f : spec.output_quant_scale,
                                       second ? 10000 : spec.output_zero_point);
  }

  ASSERT_EQ(adds.size(), spec.output_use == RandomNormalLikeOutputUse::FloatConsumer ? 2u : 1u);
  std::set<std::string> add_outputs;
  for (const auto& add : adds) {
    const auto outputs = add.at("output_names").get<std::vector<std::string>>();
    ASSERT_EQ(outputs.size(), 1u);
    const bool float_consumer = outputs[0] == "float_sum";
    ASSERT_TRUE(outputs[0] == "Y" || (spec.output_use == RandomNormalLikeOutputUse::FloatConsumer && float_consumer));
    ASSERT_TRUE(add_outputs.insert(outputs[0]).second) << "Duplicate ElementWiseAdd producer for " << outputs[0];
    const auto inputs = add.at("input_names").get<std::vector<std::string>>();
    ASSERT_EQ(inputs.size(), 2u);
    const std::string runtime_input = qdq ? "runtime_input" : (spec.input_fp16 != spec.output_fp16 ? "add_input" : "input");
    // QNN may absorb the output DQ into Add. Assert the data edge either way.
    std::string sample_input = qdq && !float_consumer ? "quant_out" : "random_out";
    if (qdq && !float_consumer && inputs[1] == "dequant_out") {
      bool connected = false;
      for (const auto& node : graph.at("nodes")) {
        if (node.at("type") == "Dequantize" && node.at("output_names") == nlohmann::json::array({"dequant_out"})) {
          AssertQnnGraphNode(node, "Dequantize", {"quant_out"}, {"dequant_out"});
          connected = true;
        }
      }
      ASSERT_TRUE(connected);
      sample_input = "dequant_out";
    }
    AssertQnnGraphNode(add, "ElementWiseAdd", {runtime_input, sample_input}, outputs);
    AssertQnnGraphTensor(tensors.at(runtime_input), spec.shape,
                         spec.output_fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32);
    AssertQnnGraphTensor(tensors.at(outputs[0]), spec.shape,
                         spec.output_fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32);
  }
}

}  // namespace test
}  // namespace onnxruntime
