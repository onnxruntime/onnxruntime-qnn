// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#pragma once

#if !defined(ORT_MINIMAL_BUILD)
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/simple/quantizelinear_specs.h"

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#endif

namespace onnxruntime::test {

inline TestInputDef<float> MakeQuantizeLinearInput() {
  const auto& spec = kQuantizeLinearTransposeU8Spec;
  return TestInputDef<float>(spec.input_shape, false, spec.input_data);
}

inline ProviderOptions MakeQuantizeLinearProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

// Accuracy executes this exact legacy model. Snapshot consumes its real
// ModelProto nodes/initializers rather than maintaining a second topology.
inline GetTestModelFn BuildQuantizeLinearTransposeU8Model() {
  return [](ModelTestBuilder& builder) {
    const auto input = MakeQuantizeLinearInput();
    MakeTestInput<float>(builder, "input0", input);
    const auto params = GetTestInputQuantParams<uint8_t>(input);
    builder.AddQuantizeLinearNode<uint8_t>("q_in", "input0", params.scale, params.zero_point, "quant_input");
    builder.AddNode("Transpose", "Transpose", {"quant_input"}, {"op_output"});
    builder.MakeOutput("Y");
    builder.AddDequantizeLinearNode<uint8_t>("dq_out", "op_output", params.scale, params.zero_point, "Y");
  };
}

inline void AssertQuantizeLinearQuantizedTensor(const nlohmann::json& tensor,
                                                const std::vector<int64_t>& shape,
                                                const QuantParams<uint8_t>& params) {
  EXPECT_EQ(tensor.at("data_type").get<uint32_t>(), static_cast<uint32_t>(QNN_DATATYPE_UFIXED_POINT_8));
  EXPECT_EQ(tensor.at("dims").get<std::vector<int64_t>>(), shape);
  const auto& quant = tensor.at("quant_params");
  ASSERT_EQ(quant.at("encoding").get<uint32_t>(), static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_SCALE_OFFSET));
  EXPECT_FLOAT_EQ(quant.at("scale_offset").at("scale").get<float>(), params.scale);
  EXPECT_EQ(quant.at("scale_offset").at("offset").get<int32_t>(), -static_cast<int32_t>(params.zero_point));
}

inline void AssertQuantizeLinearTransposeU8Graph(const nlohmann::json& root) {
  const auto& graph = root.at("graph");
  const auto& tensors = graph.at("tensors");
  const auto& nodes = graph.at("nodes");
  const nlohmann::json* quantize = nullptr;
  const nlohmann::json* transpose = nullptr;
  const nlohmann::json* dequantize = nullptr;
  size_t quantize_count = 0, transpose_count = 0, dequantize_count = 0;
  for (const auto& node : nodes) {
    const auto type = node.at("type").get<std::string>();
    if (type == "Quantize") {
      quantize = &node;
      ++quantize_count;
    } else if (type == "Transpose") {
      transpose = &node;
      ++transpose_count;
    } else if (type == "Dequantize") {
      dequantize = &node;
      ++dequantize_count;
    }
  }
  ASSERT_EQ(quantize_count, 1u);
  ASSERT_EQ(transpose_count, 1u);
  ASSERT_EQ(dequantize_count, 1u);
  ASSERT_NE(quantize, nullptr);
  ASSERT_NE(transpose, nullptr);
  ASSERT_NE(dequantize, nullptr);
  for (const auto* node : {quantize, transpose, dequantize}) {
    ASSERT_EQ(node->at("input_names").size(), 1u);
    ASSERT_EQ(node->at("output_names").size(), 1u);
  }
  const auto quantized = quantize->at("output_names")[0].get<std::string>();
  const auto transposed = transpose->at("output_names")[0].get<std::string>();
  EXPECT_EQ(transpose->at("input_names")[0], quantized);
  EXPECT_EQ(dequantize->at("input_names")[0], transposed);
  const auto& spec = kQuantizeLinearTransposeU8Spec;
  const auto params = GetTestInputQuantParams<uint8_t>(MakeQuantizeLinearInput());
  ASSERT_NO_FATAL_FAILURE(AssertQuantizeLinearQuantizedTensor(tensors.at(quantized), spec.input_shape, params));
  ASSERT_NO_FATAL_FAILURE(AssertQuantizeLinearQuantizedTensor(tensors.at(transposed), spec.output_shape, params));

  const auto& permutation = transpose->at("tensor_params").at("perm");
  ASSERT_EQ(permutation.size(), 1u);
  const auto& perm_tensor = permutation.begin().value();
  EXPECT_EQ(perm_tensor.at("dims").get<std::vector<int64_t>>(), (std::vector<int64_t>{3}));
  EXPECT_EQ(perm_tensor.at("data").get<std::vector<uint32_t>>(), (std::vector<uint32_t>{2, 1, 0}));

  size_t input_count = 0, output_count = 0;
  for (const auto& tensor : tensors) {
    input_count += tensor.at("type").get<uint32_t>() == static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_WRITE);
    output_count += tensor.at("type").get<uint32_t>() == static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_READ);
  }
  EXPECT_EQ(input_count, 1u);
  EXPECT_EQ(output_count, 1u);
  const auto& input = tensors.at("input0");
  const auto& output = tensors.at("Y");
  EXPECT_EQ(input.at("type").get<uint32_t>(), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_WRITE));
  EXPECT_EQ(output.at("type").get<uint32_t>(), static_cast<uint32_t>(QNN_TENSOR_TYPE_APP_READ));
  EXPECT_EQ(input.at("data_type").get<uint32_t>(), static_cast<uint32_t>(QNN_DATATYPE_FLOAT_32));
  EXPECT_EQ(output.at("data_type").get<uint32_t>(), static_cast<uint32_t>(QNN_DATATYPE_FLOAT_32));
  EXPECT_EQ(input.at("dims").get<std::vector<int64_t>>(), spec.input_shape);
  EXPECT_EQ(output.at("dims").get<std::vector<int64_t>>(), spec.output_shape);

  // Real HTP composition may add BF16 precision Converts at float boundaries.
  // Verify those edges; never permit a float node inside the quantized path.
  const auto q_input = quantize->at("input_names")[0].get<std::string>();
  const auto dq_output = dequantize->at("output_names")[0].get<std::string>();
  auto AssertQuantizeLinearBoundaryConvert = [&nodes, &tensors](const std::string& from, const std::string& to,
                                                                const std::vector<int64_t>& shape, const std::string& bf16_name) {
    size_t matching = 0;
    for (const auto& node : nodes) {
      if (node.at("type") == "Convert" && node.at("input_names").size() == 1u &&
          node.at("output_names").size() == 1u && node.at("input_names")[0] == from &&
          node.at("output_names")[0] == to) {
        ++matching;
      }
    }
    EXPECT_EQ(matching, 1u);
    EXPECT_EQ(tensors.at(bf16_name).at("data_type").get<uint32_t>(), static_cast<uint32_t>(QNN_DATATYPE_BFLOAT_16));
    EXPECT_EQ(tensors.at(bf16_name).at("dims").get<std::vector<int64_t>>(), shape);
  };
  if (q_input != "input0") AssertQuantizeLinearBoundaryConvert("input0", q_input, spec.input_shape, q_input);
  if (dq_output != "Y") AssertQuantizeLinearBoundaryConvert(dq_output, "Y", spec.output_shape, dq_output);
  EXPECT_EQ(nodes.size(), 3u + static_cast<size_t>(q_input != "input0") + static_cast<size_t>(dq_output != "Y"));
}

#if QNN_EP_INTERNAL_SYMBOL_ACCESS
namespace {

// MockInitializerRegistry and its installed callbacks are translation-unit
// local. Keep these registry-dependent helpers local too, so inline linkage
// cannot select a different caller's registry when this header is shared.
// Component and Snapshot both consume genuine initializer payloads. No
// generic infrastructure knows about this operator's two supported dtypes.
inline void RegisterQuantizeLinearInitializers(const ONNX_NAMESPACE::GraphProto& graph) {
  g_mock_init_reg.clear();
  for (const auto& tensor : graph.initializer()) {
    MockInitSpec spec;
    spec.elem_type = static_cast<ONNXTensorElementDataType>(tensor.data_type());
    spec.dims.assign(tensor.dims().begin(), tensor.dims().end());
    if (!tensor.raw_data().empty()) {
      spec.raw_bytes.assign(tensor.raw_data().begin(), tensor.raw_data().end());
    } else if (spec.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      spec.raw_bytes.resize(static_cast<size_t>(tensor.float_data_size()) * sizeof(float));
      if (!spec.raw_bytes.empty()) std::memcpy(spec.raw_bytes.data(), tensor.float_data().data(), spec.raw_bytes.size());
    } else if (spec.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
      for (const auto value : tensor.int32_data()) spec.raw_bytes.push_back(static_cast<uint8_t>(value));
    } else {
      throw std::invalid_argument("QuantizeLinear initializer must be float32 or uint8");
    }
    g_mock_init_reg.Add(tensor.name(), std::move(spec));
  }
}

// SingleNode Q/DQ constructors derive qparams from their three input slots.
// Keep the registry aliases only while the holder's FakeValueInfos are alive.
class QuantizeLinearNode {
 public:
  QuantizeLinearNode(MockNodeUnit node, const std::string& scale_name, const std::string& zp_name, bool quantize)
      : node_(std::move(node)) {
    const auto& io = quantize ? node_.Get().Outputs().at(0) : node_.Get().Inputs().at(0);
    const auto& params = io.quant_param.value();
    for (const auto& alias : {std::make_pair(params.scale, scale_name), std::make_pair(params.zero_point, zp_name)}) {
      const auto original = g_mock_init_reg.name_to_vi.at(alias.second);
      g_mock_init_reg.vi_to_spec[alias.first] = g_mock_init_reg.vi_to_spec.at(original);
      g_mock_init_reg.vi_to_name[alias.first] = alias.second;
      aliases_.push_back(alias.first);
    }
    // Metadata aliases let the registry API describe live graph values. They
    // are not added to vi_array/name_to_vi: only the real scalar/vector
    // parameters remain initializers, so input0 is still a runtime graph input.
    const auto inputs = Ort::ConstNode(&node_.Get().GetNode()).GetInputs();
    const auto outputs = Ort::ConstNode(&node_.Get().GetNode()).GetOutputs();
    auto RegisterQuantizeLinearIO = [this](const OrtValueInfo* value, const OrtNodeUnitIODef& definition) {
      MockInitSpec metadata;
      metadata.elem_type = definition.type;
      metadata.dims = definition.shape.value();
      g_mock_init_reg.vi_to_spec[value] = std::move(metadata);
      g_mock_init_reg.vi_to_name[value] = definition.name;
      aliases_.push_back(value);
    };
    RegisterQuantizeLinearIO(inputs.at(0), node_.Get().Inputs().at(0));
    RegisterQuantizeLinearIO(outputs.at(0), node_.Get().Outputs().at(0));
  }
  ~QuantizeLinearNode() {
    for (const auto* alias : aliases_) {
      g_mock_init_reg.vi_to_spec.erase(alias);
      g_mock_init_reg.vi_to_name.erase(alias);
      if (g_mock_chain_vi == alias) g_mock_chain_vi = nullptr;
    }
  }
  const OrtNodeUnit& Get() const { return node_.Get(); }

 private:
  MockNodeUnit node_;
  std::vector<const OrtValueInfo*> aliases_;
};

inline QuantizeLinearNode BuildQuantizeLinearU8Node(const ONNX_NAMESPACE::NodeProto& node, size_t index = 0) {
  const bool quantize = node.op_type() == "QuantizeLinear";
  if ((!quantize && node.op_type() != "DequantizeLinear") || node.input_size() != 3 || node.output_size() != 1) {
    throw std::invalid_argument("QuantizeLinear adapter requires a three-input standalone Q or DQ");
  }
  const auto& spec = kQuantizeLinearTransposeU8Spec;
  const auto& scale = g_mock_init_reg.vi_to_spec.at(g_mock_init_reg.name_to_vi.at(node.input(1)));
  const auto& zp = g_mock_init_reg.vi_to_spec.at(g_mock_init_reg.name_to_vi.at(node.input(2)));
  const auto input_type = quantize ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const auto output_type = quantize ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const auto& shape = quantize ? spec.input_shape : spec.output_shape;
  auto holder = MakeMockNodeUnit(node.op_type(),
                                 {MakeMockIODef(node.input(0), input_type, shape),
                                  MakeMockIODef(node.input(1), scale.elem_type, scale.dims),
                                  MakeMockIODef(node.input(2), zp.elem_type, zp.dims)},
                                 {MakeMockIODef(node.output(0), output_type, shape)},
                                 node.name(), node.domain(), spec.opset, index);
  return QuantizeLinearNode(std::move(holder), node.input(1), node.input(2), quantize);
}
}  // namespace
#endif

}  // namespace onnxruntime::test
#endif
