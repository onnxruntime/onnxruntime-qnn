// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "nlohmann/json.hpp"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/qlinear_conv/qlinearconv_specs.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#endif

namespace onnxruntime {
namespace test {

struct QLinearConvInputData {
  std::vector<int32_t> x;
  std::vector<int32_t> w;
  std::vector<int32_t> bias;
  float x_scale;
  int32_t x_zero_point;
  std::vector<float> w_scales;
  std::vector<int32_t> w_zero_points;
  float y_scale;
  int32_t y_zero_point;
};

template <typename QType>
inline int32_t MakeQLinearConvQuantizedValue(float value, float scale, int32_t zero_point) {
  const float quantized = std::round(value / scale) + static_cast<float>(zero_point);
  return static_cast<QType>(std::clamp(quantized,
                                       static_cast<float>(std::numeric_limits<QType>::min()),
                                       static_cast<float>(std::numeric_limits<QType>::max())));
}

template <typename XType, typename WType, typename YType>
inline QLinearConvInputData MakeQLinearConvInputData(const QLinearConvSpec& spec) {
  const auto count = [](const std::vector<int64_t>& shape) {
    return static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{}));
  };
  const auto float_x = GetFloatDataInRange(-1.0f, 1.0f, count(spec.x_shape));
  const auto float_w = GetFloatDataInRange(-0.3f, 0.3f, count(spec.w_shape));
  const auto x_params = QuantParams<XType>::Compute(-1.0f, 1.0f);
  const auto y_params = QuantParams<YType>::Compute(-4.0f, 4.0f);
  QLinearConvInputData data;
  data.x_scale = x_params.scale;
  data.x_zero_point = x_params.zero_point;
  data.y_scale = y_params.scale;
  data.y_zero_point = y_params.zero_point;
  for (const auto value : float_x) {
    data.x.push_back(MakeQLinearConvQuantizedValue<XType>(value, data.x_scale, data.x_zero_point));
  }
  data.w.resize(float_w.size());
  const size_t channels = static_cast<size_t>(spec.w_shape[0]);
  const size_t channel_size = float_w.size() / channels;
  const size_t parameter_count = spec.per_channel_weight ? channels : 1;
  for (size_t channel = 0; channel < parameter_count; ++channel) {
    const float range = spec.per_channel_weight ? 0.1f * static_cast<float>(channel + 1) : 0.3f;
    const auto params = QuantParams<WType>::Compute(-range, range);
    data.w_scales.push_back(params.scale);
    data.w_zero_points.push_back(params.zero_point);
    const size_t first = spec.per_channel_weight ? channel * channel_size : 0;
    const size_t last = spec.per_channel_weight ? first + channel_size : float_w.size();
    for (size_t i = first; i < last; ++i) {
      data.w[i] = MakeQLinearConvQuantizedValue<WType>(float_w[i], params.scale, params.zero_point);
    }
  }
  if (spec.has_bias) {
    const auto float_bias = GetFloatDataInRange(-0.1f, 0.1f, channels);
    // Preserve the legacy integer payload: even per-channel bias data uses the
    // common [-0.3, 0.3] weight range. Emitted metadata uses each actual scale.
    const float bias_scale = data.x_scale * QuantParams<WType>::Compute(-0.3f, 0.3f).scale;
    for (const auto value : float_bias) data.bias.push_back(static_cast<int32_t>(std::round(value / bias_scale)));
  }
  return data;
}

inline QLinearConvInputData MakeQLinearConvInputData(const QLinearConvSpec& spec) {
  if (spec.dtypes == QLinearConvDTypes::S8) return MakeQLinearConvInputData<int8_t, int8_t, int8_t>(spec);
  if (spec.dtypes == QLinearConvDTypes::MixedU8S8U8) return MakeQLinearConvInputData<uint8_t, int8_t, uint8_t>(spec);
  return MakeQLinearConvInputData<uint8_t, uint8_t, uint8_t>(spec);
}

// Observe actual constructed feeds/initializer bytes with existing GTest
// properties. This is setup evidence, not an extra inference or a hash layer.
inline nlohmann::json GetQLinearConvModelSetup(const ModelTestBuilder& builder, const QLinearConvSpec& spec) {
  nlohmann::json setup;
  setup["scenario"] = spec.name;
  setup["opset"] = spec.opset;
  setup["input_shape"] = spec.x_shape;
  const auto& input = builder.feeds_.at("x");
  const auto* bytes = static_cast<const uint8_t*>(input.GetTensorRawData());
  setup["x_raw_bytes"] = std::vector<uint8_t>(bytes, bytes + input.GetTensorSizeInBytes());
  for (const auto& tensor : builder.graph_->initializer()) {
    setup["initializers"][tensor.name()] = {
        {"dtype", tensor.data_type()},
        {"dims", std::vector<int64_t>(tensor.dims().begin(), tensor.dims().end())},
        {"raw_bytes", std::vector<uint8_t>(tensor.raw_data().begin(), tensor.raw_data().end())}};
  }
  return setup;
}

template <typename XType, typename WType, typename YType>
inline GetTestModelFn BuildQLinearConvModel(const QLinearConvSpec& spec) {
  return [spec](ModelTestBuilder& builder) {
    const auto data = MakeQLinearConvInputData<XType, WType, YType>(spec);
    builder.MakeInput<XType>("x", spec.x_shape, std::vector<XType>(data.x.begin(), data.x.end()));
    builder.MakeScalarInitializer<float>("x_scale", data.x_scale);
    builder.MakeScalarInitializer<XType>("x_zp", static_cast<XType>(data.x_zero_point));
    builder.MakeInitializer<WType>("w", spec.w_shape, std::vector<WType>(data.w.begin(), data.w.end()));
    const std::vector<WType> weight_zero_points(data.w_zero_points.begin(), data.w_zero_points.end());
    if (spec.per_channel_weight) {
      builder.Make1DInitializer<float>("w_scale", data.w_scales);
      builder.Make1DInitializer<WType>("w_zp", weight_zero_points);
    } else {
      builder.MakeScalarInitializer<float>("w_scale", data.w_scales[0]);
      builder.MakeScalarInitializer<WType>("w_zp", weight_zero_points[0]);
    }
    builder.MakeScalarInitializer<float>("y_scale", data.y_scale);
    builder.MakeScalarInitializer<YType>("y_zp", static_cast<YType>(data.y_zero_point));
    std::vector<std::string> inputs{"x", "x_scale", "x_zp", "w", "w_scale", "w_zp", "y_scale", "y_zp"};
    if (spec.has_bias) {
      builder.MakeInitializer<int32_t>("B", {spec.w_shape[0]}, data.bias);
      inputs.push_back("B");
    }
    std::vector<ONNX_NAMESPACE::AttributeProto> attributes;
    attributes.push_back(builder.MakeStringAttribute("auto_pad", spec.auto_pad));
    if (spec.group != 1) attributes.push_back(builder.MakeScalarAttribute("group", spec.group));
    if (!spec.pads.empty() && spec.auto_pad == "NOTSET") attributes.push_back(builder.MakeIntsAttribute("pads", spec.pads));
    if (!spec.strides.empty()) attributes.push_back(builder.MakeIntsAttribute("strides", spec.strides));
    if (!spec.dilations.empty()) attributes.push_back(builder.MakeIntsAttribute("dilations", spec.dilations));
    builder.AddNode("QLinearConv", "QLinearConv", inputs, {"y_q"}, kOnnxDomain, attributes);
    builder.MakeOutput("y");
    builder.AddNode("DequantizeLinear", "DequantizeLinear", {"y_q", "y_scale", "y_zp"}, {"y"}, kOnnxDomain);
    ::testing::Test::RecordProperty("qlinearconv_model_setup", GetQLinearConvModelSetup(builder, spec).dump());
  };
}

inline GetTestModelFn BuildQLinearConvModel(const QLinearConvSpec& spec) {
  if (spec.dtypes == QLinearConvDTypes::S8) return BuildQLinearConvModel<int8_t, int8_t, int8_t>(spec);
  if (spec.dtypes == QLinearConvDTypes::MixedU8S8U8) return BuildQLinearConvModel<uint8_t, int8_t, uint8_t>(spec);
  return BuildQLinearConvModel<uint8_t, uint8_t, uint8_t>(spec);
}

inline void AssertQLinearConvTensor(const nlohmann::json& tensor, const std::vector<int64_t>& shape,
                                    Qnn_DataType_t dtype, const std::vector<float>& scales,
                                    const std::vector<int32_t>& zero_points, int64_t axis = -1) {
  using Json = nlohmann::json;
  EXPECT_EQ(tensor.at("dims"), Json(shape));
  EXPECT_EQ(tensor.at("data_type"), dtype);
  const auto& params = tensor.at("quant_params");
  if (scales.empty()) {
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
    return;
  }
  ASSERT_EQ(scales.size(), zero_points.size());
  EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
  if (axis < 0) {
    ASSERT_EQ(scales.size(), 1u);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), scales[0]);
    EXPECT_EQ(params.at("scale_offset").at("offset"), -zero_points[0]);
  } else {
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET);
    const auto& encoding = params.at("axis_scale_offset");
    EXPECT_EQ(encoding.at("axis"), axis);
    EXPECT_EQ(encoding.at("num_scale_offsets"), scales.size());
    ASSERT_EQ(encoding.at("scale_offsets").size(), scales.size());
    for (size_t i = 0; i < scales.size(); ++i) {
      EXPECT_FLOAT_EQ(encoding.at("scale_offsets").at(i).at("scale").get<float>(), scales[i]);
      EXPECT_EQ(encoding.at("scale_offsets").at(i).at("offset"), -zero_points[i]);
    }
  }
}

inline void AssertQLinearConvTensorParameter(const nlohmann::json& node, const char* parameter,
                                             const std::vector<int64_t>& shape, const nlohmann::json& data) {
  const auto& values = node.at("tensor_params").at(parameter);
  ASSERT_EQ(values.size(), 1u);
  const auto& tensor = values.begin().value();
  EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
  EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_UINT_32);
  EXPECT_EQ(tensor.at("data"), data);
}

inline void AssertQLinearConvGraph(const nlohmann::json& graph, const QLinearConvSpec& spec) {
  using Json = nlohmann::json;
  const auto& nodes = graph.at("graph").at("nodes");
  const auto& tensors = graph.at("graph").at("tensors");
  std::map<std::string, const Json*> producers;
  const Json* conv = nullptr;
  const Json* dequantize = nullptr;
  size_t transposes = 0, reshapes = 0;
  const bool one_dimensional = spec.x_shape.size() == 3;
  const bool three_dimensional = spec.x_shape.size() == 5;
  const bool depthwise = !three_dimensional && spec.group == spec.x_shape[1] && spec.group == spec.output_shape[1];
  const std::string conv_type = three_dimensional ? QNN_OP_CONV_3D : depthwise ? QNN_OP_DEPTH_WISE_CONV_2D
                                                                               : QNN_OP_CONV_2D;
  for (const auto& node : nodes) {
    const auto type = node.at("type").get<std::string>();
    ASSERT_EQ(node.at("output_names").size(), 1u) << type;
    for (const auto& input : node.at("input_names")) ASSERT_TRUE(tensors.contains(input.get<std::string>()));
    const auto output = node.at("output_names").at(0).get<std::string>();
    ASSERT_TRUE(tensors.contains(output));
    ASSERT_TRUE(producers.emplace(output, &node).second);
    if (type == conv_type) {
      ASSERT_EQ(conv, nullptr);
      conv = &node;
    } else if (type == QNN_OP_DEQUANTIZE) {
      ASSERT_EQ(dequantize, nullptr);
      dequantize = &node;
    } else if (type == QNN_OP_TRANSPOSE) {
      ++transposes;
    } else if (type == QNN_OP_RESHAPE) {
      ++reshapes;
    } else {
      FAIL() << "Unexpected QLinearConv graph node " << type;
    }
  }
  ASSERT_NE(conv, nullptr);
  ASSERT_NE(dequantize, nullptr);
  EXPECT_EQ(transposes, 2u);
  EXPECT_EQ(reshapes, one_dimensional ? 2u : 0u);
  EXPECT_EQ(nodes.size(), one_dimensional ? 6u : 4u);
  const auto data = MakeQLinearConvInputData(spec);
  const auto x_type = spec.dtypes == QLinearConvDTypes::S8 ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto w_type = spec.dtypes == QLinearConvDTypes::U8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_SFIXED_POINT_8;
  const auto y_type = x_type;
  const std::vector<float> x_scales{data.x_scale}, y_scales{data.y_scale};
  const std::vector<int32_t> x_zps{data.x_zero_point}, y_zps{data.y_zero_point};
  auto cf_input = spec.x_shape;
  auto cf_output = spec.output_shape;
  if (one_dimensional) {
    cf_input.insert(cf_input.begin() + 2, 1);
    cf_output.insert(cf_output.begin() + 2, 1);
  }
  auto cl_input = cf_input;
  auto cl_output = cf_output;
  std::rotate(cl_input.begin() + 1, cl_input.begin() + 2, cl_input.end());
  std::rotate(cl_output.begin() + 1, cl_output.begin() + 2, cl_output.end());
  const std::vector<int64_t> to_cl = three_dimensional ? std::vector<int64_t>{0, 2, 3, 4, 1} : std::vector<int64_t>{0, 2, 3, 1};
  const std::vector<int64_t> to_cf = three_dimensional ? std::vector<int64_t>{0, 4, 1, 2, 3} : std::vector<int64_t>{0, 3, 1, 2};
  ASSERT_EQ(conv->at("input_names").size(), spec.has_bias ? 3u : 2u);
  const auto x_cl = conv->at("input_names").at(0).get<std::string>();
  ASSERT_NE(producers.find(x_cl), producers.end());
  const auto& input_transpose = *producers.at(x_cl);
  EXPECT_EQ(input_transpose.at("type"), QNN_OP_TRANSPOSE);
  ASSERT_EQ(input_transpose.at("input_names").size(), 1u);
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensorParameter(input_transpose, QNN_OP_TRANSPOSE_PARAM_PERM, {static_cast<int64_t>(to_cl.size())}, Json(to_cl)));
  const auto x_cf = input_transpose.at("input_names").at(0).get<std::string>();
  if (one_dimensional) {
    ASSERT_NE(producers.find(x_cf), producers.end());
    const auto& reshape = *producers.at(x_cf);
    EXPECT_EQ(reshape.at("type"), QNN_OP_RESHAPE);
    EXPECT_EQ(reshape.at("input_names"), (Json{"x"}));
  } else {
    EXPECT_EQ(x_cf, "x");
  }
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at("x"), spec.x_shape, x_type, x_scales, x_zps));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at(x_cf), cf_input, x_type, x_scales, x_zps));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at(x_cl), cl_input, x_type, x_scales, x_zps));

  const auto weight = conv->at("input_names").at(1).get<std::string>();
  std::vector<int64_t> weight_shape(spec.w_shape.begin() + 2, spec.w_shape.end());
  if (one_dimensional) weight_shape.insert(weight_shape.begin(), 1);
  weight_shape.push_back(spec.w_shape[1]);
  weight_shape.push_back(spec.w_shape[0]);
  EXPECT_EQ(tensors.at(weight).at("type"), QNN_TENSOR_TYPE_STATIC);
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at(weight), weight_shape, w_type, data.w_scales,
                                                  data.w_zero_points, spec.per_channel_weight ? static_cast<int64_t>(weight_shape.size() - 1) : -1));
  if (spec.has_bias) {
    EXPECT_EQ(conv->at("input_names").at(2), "B");
    EXPECT_EQ(tensors.at("B").at("type"), QNN_TENSOR_TYPE_STATIC);
    std::vector<float> bias_scales;
    for (const auto scale : data.w_scales) bias_scales.push_back(data.x_scale * scale);
    ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at("B"), {spec.w_shape[0]}, QNN_DATATYPE_SFIXED_POINT_32,
                                                    bias_scales, std::vector<int32_t>(bias_scales.size(), 0), spec.per_channel_weight ? 0 : -1));
  } else {
    EXPECT_FALSE(tensors.contains("B"));
  }

  ASSERT_EQ(dequantize->at("input_names"), (Json{"y_q"}));
  EXPECT_EQ(dequantize->at("output_names"), (Json{"y"}));
  ASSERT_NE(producers.find("y_q"), producers.end());
  const Json* output_transpose = producers.at("y_q");
  if (one_dimensional) {
    EXPECT_EQ(output_transpose->at("type"), QNN_OP_RESHAPE);
    ASSERT_EQ(output_transpose->at("input_names").size(), 1u);
    const auto y_cf = output_transpose->at("input_names").at(0).get<std::string>();
    ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at(y_cf), cf_output, y_type, y_scales, y_zps));
    ASSERT_NE(producers.find(y_cf), producers.end());
    output_transpose = producers.at(y_cf);
  }
  EXPECT_EQ(output_transpose->at("type"), QNN_OP_TRANSPOSE);
  EXPECT_EQ(output_transpose->at("input_names"), conv->at("output_names"));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensorParameter(*output_transpose, QNN_OP_TRANSPOSE_PARAM_PERM, {static_cast<int64_t>(to_cf.size())}, Json(to_cf)));
  const auto y_cl = conv->at("output_names").at(0).get<std::string>();
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at(y_cl), cl_output, y_type, y_scales, y_zps));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at("y_q"), spec.output_shape, y_type, y_scales, y_zps));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensor(tensors.at("y"), spec.output_shape, QNN_DATATYPE_FLOAT_32, {}, {}));

  const size_t spatial_rank = three_dimensional ? 3 : 2;
  auto strides = spec.strides.empty() ? std::vector<int64_t>(spec.x_shape.size() - 2, 1) : spec.strides;
  auto dilations = spec.dilations.empty() ? std::vector<int64_t>(spec.x_shape.size() - 2, 1) : spec.dilations;
  auto pads = spec.pads.empty() ? std::vector<int64_t>((spec.x_shape.size() - 2) * 2, 0) : spec.pads;
  if (one_dimensional) {
    strides.insert(strides.begin(), 1);
    dilations.insert(dilations.begin(), 1);
    pads = {0, pads[0], 0, pads[1]};
  }
  Json pad_matrix = Json::array();
  for (size_t i = 0; i < spatial_rank; ++i) {
    int64_t head = pads[i], tail = pads[i + spatial_rank];
    if (spec.auto_pad == "SAME_UPPER") {
      const int64_t total = std::max(int64_t{0}, (cf_output[i + 2] - 1) * strides[i] +
                                                     (weight_shape[i] - 1) * dilations[i] + 1 - cf_input[i + 2]);
      head = total / 2;
      tail = total - head;
    }
    pad_matrix.push_back(Json{head, tail});
  }
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensorParameter(*conv, QNN_OP_CONV_2D_PARAM_STRIDE, {static_cast<int64_t>(spatial_rank)}, Json(strides)));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensorParameter(*conv, QNN_OP_CONV_2D_PARAM_DILATION, {static_cast<int64_t>(spatial_rank)}, Json(dilations)));
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvTensorParameter(*conv, QNN_OP_CONV_2D_PARAM_PAD_AMOUNT, {static_cast<int64_t>(spatial_rank), 2}, pad_matrix));
  if (depthwise) {
    EXPECT_FALSE(conv->at("scalar_params").contains(QNN_OP_CONV_2D_PARAM_GROUP));
  } else {
    EXPECT_EQ(conv->at("scalar_params").at(QNN_OP_CONV_2D_PARAM_GROUP), (Json{{std::to_string(QNN_DATATYPE_UINT_32), spec.group}}));
  }
}

inline void AssertQLinearConvGraphDump(const std::filesystem::path& directory, const QLinearConvSpec& spec) {
  std::vector<std::filesystem::path> partitions;
  ASSERT_TRUE(std::filesystem::is_directory(directory));
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".json" &&
        entry.path().filename().string().rfind("QNNExecutionProvider_", 0) == 0 &&
        entry.path().filename().string().find("_tensor_log.") == std::string::npos) {
      partitions.push_back(entry.path());
    }
  }
  ASSERT_EQ(partitions.size(), 1u) << directory;
  std::ifstream input(partitions[0]);
  ASSERT_TRUE(input.good());
  const auto graph = nlohmann::json::parse(input);
  // These are the actual session graph edges and qparams. Session JSON does
  // not expose static buffers; their byte assertions belong to Snapshot.
  ASSERT_NO_FATAL_FAILURE(AssertQLinearConvGraph(graph, spec));
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS

inline void AssertQLinearConvStaticPayload(qnn::QnnModelWrapper& wrapper,
                                           const ONNX_NAMESPACE::ModelProto& model, const QLinearConvSpec& spec) {
  const nlohmann::json* conv = nullptr;
  const auto& graph = wrapper.GetQnnJSONGraph();
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type") == QNN_OP_CONV_2D || node.at("type") == QNN_OP_CONV_3D ||
        node.at("type") == QNN_OP_DEPTH_WISE_CONV_2D) {
      ASSERT_EQ(conv, nullptr);
      conv = &node;
    }
  }
  ASSERT_NE(conv, nullptr);
  const ONNX_NAMESPACE::TensorProto* weight = nullptr;
  const ONNX_NAMESPACE::TensorProto* bias = nullptr;
  for (const auto& initializer : model.graph().initializer()) {
    if (initializer.name() == "w") weight = &initializer;
    if (initializer.name() == "B") bias = &initializer;
  }
  ASSERT_NE(weight, nullptr);
  const size_t channels = static_cast<size_t>(spec.w_shape[1]);
  const size_t outputs = static_cast<size_t>(spec.w_shape[0]);
  const size_t spatial = weight->raw_data().size() / (channels * outputs);
  std::vector<uint8_t> expected(weight->raw_data().size());
  // Independent OI<spatial> -> <spatial>IO indexing. Do not invoke the
  // production transpose helper as the oracle for its own output bytes.
  for (size_t o = 0; o < outputs; ++o) {
    for (size_t c = 0; c < channels; ++c) {
      for (size_t s = 0; s < spatial; ++s) {
        expected[(s * channels + c) * outputs + o] =
            static_cast<uint8_t>(weight->raw_data()[(o * channels + c) * spatial + s]);
      }
    }
  }
  const auto name = conv->at("input_names").at(1).get<std::string>();
  const auto& tensors = wrapper.GetModelTensorsMap();
  ASSERT_NE(tensors.find(name), tensors.end());
  const auto& weight_tensor = tensors.at(name).GetQnnTensor();
  EXPECT_EQ(qnn::GetQnnTensorType(weight_tensor), QNN_TENSOR_TYPE_STATIC);
  const auto& buffer = qnn::GetQnnTensorClientBuf(weight_tensor);
  ASSERT_EQ(buffer.dataSize, expected.size());
  ASSERT_NE(buffer.data, nullptr);
  EXPECT_EQ(std::memcmp(buffer.data, expected.data(), expected.size()), 0);
  if (spec.has_bias) {
    ASSERT_NE(bias, nullptr);
    EXPECT_EQ(conv->at("input_names").at(2), "B");
    ASSERT_NE(tensors.find("B"), tensors.end());
    const auto& bias_tensor = tensors.at("B").GetQnnTensor();
    EXPECT_EQ(qnn::GetQnnTensorType(bias_tensor), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(qnn::GetQnnTensorDataType(bias_tensor), QNN_DATATYPE_SFIXED_POINT_32);
    // Both original bias variants deliberately have this same int32 payload.
    constexpr std::array<int32_t, 4> canonical_bias{-5419, -1806, 1806, 5419};
    ASSERT_EQ(bias->raw_data().size(), sizeof(canonical_bias));
    EXPECT_EQ(std::memcmp(bias->raw_data().data(), canonical_bias.data(), sizeof(canonical_bias)), 0);
    const auto& bias_buffer = qnn::GetQnnTensorClientBuf(bias_tensor);
    ASSERT_EQ(bias_buffer.dataSize, sizeof(canonical_bias));
    ASSERT_NE(bias_buffer.data, nullptr);
    EXPECT_EQ(std::memcmp(bias_buffer.data, canonical_bias.data(), sizeof(canonical_bias)), 0);
  } else {
    EXPECT_EQ(bias, nullptr);
    EXPECT_EQ(conv->at("input_names").size(), 2u);
  }
}

#endif  // QNN_EP_INTERNAL_SYMBOL_ACCESS

}  // namespace test
}  // namespace onnxruntime
