// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/tile/tile_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime {
namespace test {

inline std::vector<int64_t> MakeTileOutputShape(const TileQDQSpec& spec) {
  std::vector<int64_t> output_shape;
  output_shape.reserve(spec.input_shape.size());
  for (size_t i = 0; i < spec.input_shape.size(); ++i) {
    output_shape.push_back(spec.input_shape[i] * spec.repeats[i]);
  }
  return output_shape;
}

inline Qnn_DataType_t TileQuantizedDataType(const TileQDQSpec& spec) {
  return spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? QNN_DATATYPE_UFIXED_POINT_8
                                                               : QNN_DATATYPE_UFIXED_POINT_16;
}

// Follow Tile's edges to the graph boundaries, whose types are set by the caller's model.
inline void AssertTileGraph(const nlohmann::json& json, const TileQDQSpec& spec, Qnn_DataType_t boundary_dtype) {
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const nlohmann::json* tile = nullptr;
  size_t tile_count = 0;
  for (const auto& node : nodes) {
    if (node.at("type") == "Tile") {
      tile = &node;
      ++tile_count;
    }
  }
  ASSERT_EQ(tile_count, 1u);
  ASSERT_EQ(tile->at("input_names").size(), 1u);
  ASSERT_EQ(tile->at("output_names").size(), 1u);
  const auto input_name = tile->at("input_names").at(0).get<std::string>();
  const auto output_name = tile->at("output_names").at(0).get<std::string>();
  EXPECT_NE(input_name, output_name);
  AssertQnnGraphNode(*tile, "Tile", {input_name}, {output_name});

  const auto& multiples = tile->at("tensor_params").at("multiples");
  ASSERT_EQ(multiples.size(), 1u);
  const auto multiples_tensor = multiples.begin().value();
  AssertQnnGraphTensor(multiples_tensor, {static_cast<int64_t>(spec.repeats.size())},
                       QNN_DATATYPE_UINT_32);
  EXPECT_EQ(multiples_tensor.at("type"), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(multiples_tensor.at("data"), nlohmann::json(spec.repeats));

  ASSERT_TRUE(spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
              spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
  const auto dtype = TileQuantizedDataType(spec);
  const auto& input = graph.at("tensors").at(input_name);
  const auto& output = graph.at("tensors").at(output_name);
  AssertQnnGraphTensor(input, spec.input_shape, dtype);
  AssertQnnGraphTensor(output, MakeTileOutputShape(spec), dtype);

  const TestInputDef<float> input_def(spec.input_shape, false, spec.input_data);
  float scale;
  int32_t offset;
  if (spec.qdq_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    const auto qparams = GetTestInputQuantParams<uint8_t>(input_def);
    scale = qparams.scale;
    offset = -static_cast<int32_t>(qparams.zero_point);
  } else {
    const auto qparams = GetTestInputQuantParams<uint16_t>(input_def);
    scale = qparams.scale;
    offset = -static_cast<int32_t>(qparams.zero_point);
  }
  const auto& qparams = input.at("quant_params");
  ASSERT_EQ(qparams.at("definition"), QNN_DEFINITION_DEFINED);
  ASSERT_EQ(qparams.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  EXPECT_FLOAT_EQ(qparams.at("scale_offset").at("scale").get<float>(), scale);
  EXPECT_EQ(qparams.at("scale_offset").at("offset"), offset);
  AssertQnnGraphQuantParamsEqual(input, output);
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, input_name, true, spec.input_shape, boundary_dtype));
  ASSERT_NO_FATAL_FAILURE(AssertQnnGraphBoundary(json, output_name, false, MakeTileOutputShape(spec), boundary_dtype));
}

}  // namespace test
}  // namespace onnxruntime
