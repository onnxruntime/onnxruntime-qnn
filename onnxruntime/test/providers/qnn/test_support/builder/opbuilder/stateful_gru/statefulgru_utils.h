// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "QnnOpDef.h"
#include "QnnTypes.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_gru/statefulgru_specs.h"

namespace onnxruntime::test {
inline TestInputDef<float> MakeStatefulGruInput(const StatefulGruSpec& s, const std::string& name) {
  const int64_t dirs = std::string(s.direction) == "bidirectional" ? 2 : 1;
  std::vector<int64_t> shape;
  float value = 0;
  if (name == "X") {
    shape = {s.sequence, s.batch, s.input};
    value = 0.25f;
  } else if (name == "W") {
    shape = {dirs, 3 * s.hidden, s.input};
    value = 0.10f;
  } else if (name == "R") {
    shape = {dirs, 3 * s.hidden, s.hidden};
    value = 0.05f;
  } else if (name == "B") {
    shape = {dirs, 6 * s.hidden};
  } else {
    shape = {dirs, s.batch, s.hidden};
  }
  if (!s.literal) return {shape, false, -1.0f, 1.0f};
  size_t count = 1;
  for (auto dim : shape) count *= static_cast<size_t>(dim);
  return {shape, false, std::vector<float>(count, value)};
}
inline GetTestModelFn BuildStatefulGruFp32Model(const StatefulGruSpec& s) {
  return [s](ModelTestBuilder& builder) {
    for (const char* name : {"X", "W", "R"}) MakeTestInput(builder, name, MakeStatefulGruInput(s, name));
    std::vector<std::string> inputs{"X", "W", "R", "", "", ""};
    if (s.bias) {
      MakeTestInput(builder, "B", MakeStatefulGruInput(s, "B"));
      inputs[3] = "B";
    }
    if (s.initial_h) {
      MakeTestInput(builder, "initial_h", MakeStatefulGruInput(s, "initial_h"));
      inputs[5] = "initial_h";
    }
    if (s.reset) {
      builder.MakeInput<bool>("sgru_reset", {}, {false});
      inputs.push_back("sgru_reset");
    }
    const int64_t dirs = std::string(s.direction) == "bidirectional" ? 2 : 1;
    if (s.y) builder.MakeOutput<float>("Y", std::vector<int64_t>{s.sequence, dirs, s.batch, s.hidden});
    if (s.yh) builder.MakeOutput<float>("Y_h", std::vector<int64_t>{dirs, s.batch, s.hidden});
    builder.AddNode("sgru", "StatefulGru", inputs, {s.y ? "Y" : "", s.yh ? "Y_h" : ""}, "qti_aisw",
                    {builder.MakeStringAttribute("direction", s.direction), builder.MakeScalarAttribute("hidden_size", static_cast<int64_t>(s.hidden)), builder.MakeScalarAttribute("linear_before_reset", s.linear_before_reset)});
  };
}
inline ProviderOptions MakeStatefulGruProviderOptions(const StatefulGruSpec& s) {
  ProviderOptions options{{"backend_type", "htp"}};
  if (s.kind != StatefulGruDataKind::Fp32) options["offload_graph_io_quantization"] = "0";
  return options;
}
// Follow each emitted Gru's consumed reset edge into the actual wrapper buffer.
// JSON exposes metadata, so the synthesized byte must be read from the tensor.
inline void AssertStatefulGruDefaultResetBuffer(qnn::QnnModelWrapper& wrapper, const StatefulGruSpec& s) {
  ASSERT_FALSE(s.reset);
  const auto& graph = wrapper.GetQnnJSONGraph();
  const auto& tensors = wrapper.GetModelTensorsMap();
  size_t resets = 0;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type") != QNN_OP_GRU) continue;
    ++resets;
    ASSERT_EQ(node.at("input_names").size(), 15u);
    const auto reset_name = node.at("input_names").at(14).get<std::string>();
    const auto reset = tensors.find(reset_name);
    ASSERT_NE(reset, tensors.end()) << reset_name;
    const auto& tensor = reset->second;
    EXPECT_EQ(tensor.GetTensorType(), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(tensor.GetTensorDataType(), QNN_DATATYPE_BOOL_8);
    ASSERT_EQ(tensor.GetTensorRank(), 1u);
    EXPECT_EQ(tensor.GetTensorDims(), (std::vector<uint32_t>{1}));
    EXPECT_EQ(tensor.GetQnnQuantParams().Get().encodingDefinition, QNN_DEFINITION_UNDEFINED);
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor.GetQnnTensor());
    ASSERT_EQ(buffer.dataSize, 1u);
    ASSERT_NE(buffer.data, nullptr);
    EXPECT_EQ(*static_cast<const uint8_t*>(buffer.data), 0);
  }
  EXPECT_EQ(resets, std::string(s.direction) == "bidirectional" ? 2u : 1u);
}
// Preserve legacy feed creation and RNG draw order: X, W, R, B, initial_h.
template <typename QType>
inline GetTestModelFn BuildStatefulGruQDQModel(const StatefulGruSpec& s) {
  static_assert(std::is_same_v<QType, uint8_t> || std::is_same_v<QType, uint16_t>);
  return [s](ModelTestBuilder& builder) {
    const auto x = MakeStatefulGruInput(s, "X");
    const auto w = MakeStatefulGruInput(s, "W");
    const auto r = MakeStatefulGruInput(s, "R");
    const auto b = MakeStatefulGruInput(s, "B");
    const auto h = MakeStatefulGruInput(s, "initial_h");
    const auto add_input = [&](const char* name, const TestInputDef<float>& def) {
      MakeTestInput(builder, name, def);
      const auto qp = GetTestInputQuantParams<QType>(def);
      return AddQDQNodePair<QType>(builder, std::string("qdq_") + name, name, qp.scale, qp.zero_point);
    };
    std::vector<std::string> inputs;
    inputs.push_back(add_input("X", x));
    inputs.push_back(add_input("W", w));
    inputs.push_back(add_input("R", r));
    const auto x_qp = GetTestInputQuantParams<QType>(x);
    const auto w_qp = GetTestInputQuantParams<QType>(w);
    // The legacy bias helper generates an INT32 feed directly; it is not a float Q/DQ pair.
    inputs.push_back(s.bias ? MakeTestQDQBiasInput(builder, "B", b, x_qp.scale * w_qp.scale) : "");
    inputs.push_back("");  // sequence_lens
    inputs.push_back(s.initial_h ? add_input("initial_h", h) : "");
    if (s.reset) {
      builder.MakeInput<bool>("sgru_reset", {}, {false});
      inputs.push_back("sgru_reset");
    }
    const int64_t dirs = std::string(s.direction) == "bidirectional" ? 2 : 1;
    const auto make_output = [&](const char* name, const std::vector<int64_t>& shape) {
      auto* vi = builder.model_.mutable_graph()->add_value_info();
      vi->set_name(name);
      auto* tensor = vi->mutable_type()->mutable_tensor_type();
      tensor->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      for (int64_t dim : shape) tensor->mutable_shape()->add_dim()->set_dim_value(dim);
    };
    if (s.y) make_output("gru_Y", {s.sequence, dirs, s.batch, s.hidden});
    if (s.yh) make_output("gru_Y_h", {dirs, s.batch, s.hidden});
    builder.AddNode("sgru", "StatefulGru", inputs, {s.y ? "gru_Y" : "", s.yh ? "gru_Y_h" : ""},
                    kQtiAiswDomain,
                    {builder.MakeStringAttribute("direction", s.direction),
                     builder.MakeScalarAttribute("hidden_size", static_cast<int64_t>(s.hidden)),
                     builder.MakeScalarAttribute("linear_before_reset", s.linear_before_reset)});
    // Legacy output parameters equal X parameters; no CPU-output calibration.
    if (s.y) AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_Y", "gru_Y", x_qp.scale, x_qp.zero_point);
    if (s.yh) AddQDQNodePairWithOutputAsGraphOutput<QType>(builder, "qdq_Y_h", "gru_Y_h", x_qp.scale, x_qp.zero_point);
  };
}
inline GetTestModelFn BuildStatefulGruQDQU8Model(const StatefulGruSpec& s) { return BuildStatefulGruQDQModel<uint8_t>(s); }
inline GetTestModelFn BuildStatefulGruQDQU16Model(const StatefulGruSpec& s) { return BuildStatefulGruQDQModel<uint16_t>(s); }

inline GetTestModelFn BuildStatefulGruModel(const StatefulGruSpec& spec) {
  switch (spec.kind) {
    case StatefulGruDataKind::Fp32:
      return BuildStatefulGruFp32Model(spec);
    case StatefulGruDataKind::QDQU8:
      return BuildStatefulGruQDQU8Model(spec);
    case StatefulGruDataKind::QDQU16:
      return BuildStatefulGruQDQU16Model(spec);
  }
  throw std::invalid_argument("Unknown StatefulGru data kind");
}

inline void CompleteStatefulGruModel(ModelTestBuilder& builder, int opset) {
  for (const auto& [domain, version] : std::array<std::pair<const char*, int>, 3>{{{"", opset}, {kMSDomain, 1}, {kQtiAiswDomain, 1}}}) {
    const auto& imports = builder.model_.opset_import();
    const auto existing = std::find_if(imports.begin(), imports.end(),
                                       [&](const auto& entry) { return entry.domain() == domain; });
    if (existing != imports.end()) {
      if (existing->version() != version) throw std::invalid_argument("Conflicting StatefulGru model opset");
      continue;
    }
    auto* entry = builder.model_.add_opset_import();
    entry->set_domain(domain);
    entry->set_version(version);
  }
  builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
}

inline GetTestModelFn BuildStatefulGruCpuReferenceModel(const StatefulGruSpec& s) {
  // Standard GRU is an independent oracle. Accuracy feeds back its mutable hidden state.
  if (std::string_view(s.direction) != "forward" || s.bias || !s.y || !s.yh || s.initial_h || !s.reset ||
      !s.literal || s.kind != StatefulGruDataKind::Fp32) {
    throw std::invalid_argument("StatefulGru CPU reference requires the forward FP32 state-feedback scenario");
  }
  return [s](ModelTestBuilder& builder) {
    for (const char* name : {"X", "W", "R"}) MakeTestInput(builder, name, MakeStatefulGruInput(s, name));
    MakeTestInput(builder, "initial_h", TestInputDef<float>({1, s.batch, s.hidden}, false, std::vector<float>(s.batch * s.hidden, 0.0f)));
    builder.MakeOutput<float>("Y", std::vector<int64_t>{s.sequence, 1, s.batch, s.hidden});
    builder.MakeOutput<float>("Y_h", std::vector<int64_t>{1, s.batch, s.hidden});
    builder.AddNode("gru_reference", "GRU", {"X", "W", "R", "", "", "initial_h"}, {"Y", "Y_h"}, "",
                    {builder.MakeStringAttribute("direction", s.direction), builder.MakeScalarAttribute("hidden_size", static_cast<int64_t>(s.hidden)), builder.MakeScalarAttribute("linear_before_reset", s.linear_before_reset)});
  };
}

// Expose the actual legal test model through the maintained fake OrtGraph API.
// Group selection, NodeUnit creation and translation still run production code.
class StatefulGruModelGraph {
 public:
  explicit StatefulGruModelGraph(const ModelTestBuilder& model) {
    const auto& proto = model.model_.graph();
    const auto add_metadata = [&](const auto& vi) {
      const auto& tensor = vi.type().tensor_type();
      auto& value = GetStatefulGruValue(vi.name());
      value.elem_type = static_cast<ONNXTensorElementDataType>(tensor.elem_type());
      for (const auto& dim : tensor.shape().dim()) {
        if (!dim.has_dim_value()) throw std::invalid_argument("Unexpected symbolic StatefulGru test shape");
        value.shape.push_back(dim.dim_value());
      }
      return &value;
    };
    for (const auto& vi : proto.input()) {
      auto* value = add_metadata(vi);
      const auto info = model.feeds_.at(vi.name()).GetTensorTypeAndShapeInfo();
      EXPECT_EQ(value->elem_type, info.GetElementType()) << vi.name();
      EXPECT_EQ(value->shape, info.GetShape()) << vi.name();
      graph.inputs.push_back(value);
    }
    EXPECT_EQ(graph.inputs.size(), model.feeds_.size());
    for (const auto& vi : proto.value_info()) add_metadata(vi);
    for (const auto& vi : proto.output()) {
      auto* value = add_metadata(vi);
      value->graph_output = true;
      graph.outputs.push_back(value);
    }
    for (const auto& tensor : proto.initializer()) {
      auto& value = GetStatefulGruValue(tensor.name());
      value.elem_type = static_cast<ONNXTensorElementDataType>(tensor.data_type());
      value.shape.assign(tensor.dims().begin(), tensor.dims().end());
      const auto& raw = tensor.raw_data();
      if (raw.empty()) throw std::invalid_argument("StatefulGru test initializer requires raw data");
      value.data.resize((raw.size() + sizeof(uint64_t) - 1) / sizeof(uint64_t));
      std::memcpy(value.data.data(), raw.data(), raw.size());
      graph.initializers.push_back(&value);
    }

    graph.nodes.reserve(proto.node_size());
    for (const auto& src : proto.node()) {
      const auto& imports = model.model_.opset_import();
      const auto imported = std::find_if(imports.begin(), imports.end(),
                                         [&](const auto& entry) { return entry.domain() == src.domain(); });
      if (imported == imports.end()) throw std::invalid_argument("StatefulGru test node has no domain import");
      auto& node = graph.nodes.emplace_back();
      node.name = src.name();
      node.op_type = src.op_type();
      node.domain = src.domain();
      node.since_version = static_cast<int>(imported->version());
      node.id = graph.nodes.size() - 1;
      for (const auto& name : src.input()) {
        auto* value = name.empty() ? nullptr : &values_.at(name);
        node.inputs.push_back(value);
        if (value) value->consumers.push_back(&node);
      }
      for (const auto& name : src.output()) {
        auto* value = name.empty() ? nullptr : &GetStatefulGruValue(name);
        node.outputs.push_back(value);
        if (value) value->producer = &node;
      }
      if (node.op_type == "StatefulGru") {
        target = &node;
      } else if (node.op_type == "QuantizeLinear" || node.op_type == "DequantizeLinear") {
        // The QDQ helpers omit intermediate ValueInfo; their per-tensor Q/DQ
        // preserve input shape and take quantized type from the zero point.
        auto& out = *node.outputs.at(0);
        const auto type = node.op_type == "QuantizeLinear" ? node.inputs.at(2)->elem_type
                                                           : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        EXPECT_TRUE(out.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED || out.elem_type == type);
        const auto& shape = node.inputs.at(0)->shape;
        EXPECT_TRUE(out.shape.empty() || out.shape == shape);
        out.elem_type = type;
        out.shape = shape;
      } else {
        throw std::invalid_argument("Unexpected node in StatefulGru test graph");
      }
      for (const auto& attr : src.attribute()) {
        if (attr.type() == ONNX_NAMESPACE::AttributeProto_AttributeType_STRING) {
          attributes_.push_back(FakeOpAttr::MakeString(attr.name(), attr.s()));
        } else if (attr.type() == ONNX_NAMESPACE::AttributeProto_AttributeType_INT) {
          attributes_.push_back(FakeOpAttr::MakeInt64(attr.name(), attr.i()));
        } else {
          throw std::invalid_argument("Unexpected attribute in StatefulGru test graph");
        }
        node.attrs.emplace(attr.name(), &attributes_.back());
      }
    }
  }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(StatefulGruModelGraph);

  FakeGraph graph;
  const FakeNode* target = nullptr;

  static void InstallStatefulGruGraphStubs(OrtApi& api) {
    InstallFakeGraphApiStubs(api);
    api.Graph_GetModelPath = StubMockGraphGetModelPath;
    api.ValueInfo_GetExternalInitializerInfo = StubMockValueInfoGetExternal;
    api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = FromStatefulGruValueInfo(vi).graph_output;
      return nullptr;
    };
    api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = !FromStatefulGruValueInfo(vi).data.empty();
      return nullptr;
    };
    api.ValueInfo_GetInitializerValue = [](const OrtValueInfo* vi, const OrtValue** out) noexcept -> OrtStatus* {
      *out = FromStatefulGruValueInfo(vi).data.empty() ? nullptr : reinterpret_cast<const OrtValue*>(vi);
      return nullptr;
    };
    api.GetTensorMutableData = [](OrtValue* value, void** out) noexcept -> OrtStatus* {
      auto& initializer = const_cast<Value&>(FromStatefulGruValueInfo(reinterpret_cast<const OrtValueInfo*>(value)));
      *out = initializer.data.data();
      return nullptr;
    };
    api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      *out = FromStatefulGruValueInfo(reinterpret_cast<const OrtValueInfo*>(value)).data.data();
      return nullptr;
    };
  }

 private:
  struct Value : FakeValueInfo {
    bool graph_output = false;
    std::vector<uint64_t> data;
  };

  Value& GetStatefulGruValue(const std::string& name) {
    auto [it, inserted] = values_.try_emplace(name);
    if (inserted) {
      it->second.name = name;
      it->second.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
    return it->second;
  }

  static const Value& FromStatefulGruValueInfo(const OrtValueInfo* vi) {
    return static_cast<const Value&>(*reinterpret_cast<const FakeValueInfo*>(vi));
  }

  std::map<std::string, Value> values_;
  std::deque<FakeOpAttr> attributes_;
};

inline std::unique_ptr<qnn::QnnModelWrapper> MakeStatefulGruWrapper(
    OpBuilderTestContext& ctx, const FakeGraph& graph) {
  const auto fill_io = [](qnn::GraphInputOutputInfo& info, const std::vector<FakeValueInfo*>& values) {
    for (const auto* value : values) {
      info.indices.emplace(value->name, info.names.size());
      info.names.push_back(value->name);
    }
  };
  fill_io(ctx.input_info, graph.inputs);
  fill_io(ctx.output_info, graph.outputs);
  ctx.backend_manager.BackendType() = qnn::QnnBackendType::HTP;
  qnn::ModelSettings settings{};
  settings.offload_graph_io_quantization = false;
  return std::make_unique<qnn::QnnModelWrapper>(*graph.AsGraph(), ctx.api_ptrs, ctx.ort_logger,
                                                *ctx.backend_manager.GetMutable(), ctx.input_info, ctx.output_info,
                                                settings);
}

// Follow real producer edges, including common floating-point precision conversions.
inline void AssertStatefulGruGraph(const nlohmann::json& json, const StatefulGruSpec& s) {
  using Json = nlohmann::json;
  const auto& nodes = json.at("graph").at("nodes");
  const auto& tensors = json.at("graph").at("tensors");
  std::map<std::string, const Json*> producers;
  std::vector<const Json*> grus;
  for (const auto& node : nodes) {
    for (const auto& name : node.at("output_names")) {
      ASSERT_TRUE(tensors.contains(name.get<std::string>()));
      EXPECT_TRUE(producers.emplace(name.get<std::string>(), &node).second);
    }
    for (const auto& name : node.at("input_names")) ASSERT_TRUE(tensors.contains(name.get<std::string>()));
    if (node.at("type") == QNN_OP_GRU) grus.push_back(&node);
  }
  const auto source = [&](std::string name, bool qdq = false) {
    for (size_t n = 0; n < nodes.size(); ++n) {
      auto p = producers.find(name);
      if (p == producers.end()) break;
      const auto& type = p->second->at("type");
      if (type != QNN_OP_CONVERT && type != QNN_OP_CAST && !(qdq && (type == QNN_OP_QUANTIZE || type == QNN_OP_DEQUANTIZE))) break;
      EXPECT_EQ(p->second->at("input_names").size(), 1u);
      EXPECT_EQ(p->second->at("output_names").size(), 1u);
      name = p->second->at("input_names").at(0).get<std::string>();
    }
    return name;
  };
  // Every emitted edge has one producer or a legal graph/static source.
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    const auto ownership = it.value().at("type").get<uint32_t>();
    if (producers.count(it.key()))
      EXPECT_TRUE(ownership == QNN_TENSOR_TYPE_NATIVE || ownership == QNN_TENSOR_TYPE_APP_READ);
    else
      EXPECT_TRUE(ownership == QNN_TENSOR_TYPE_APP_WRITE || ownership == QNN_TENSOR_TYPE_STATIC);
  }
  // Cast/Convert precision bridges preserve shape and an unquantized floating-point domain.
  for (const auto& node : nodes) {
    if (node.at("type") != QNN_OP_CAST && node.at("type") != QNN_OP_CONVERT) continue;
    ASSERT_EQ(node.at("input_names").size(), 1u);
    ASSERT_EQ(node.at("output_names").size(), 1u);
    const auto& input = tensors.at(node.at("input_names").at(0).get<std::string>());
    const auto& output = tensors.at(node.at("output_names").at(0).get<std::string>());
    EXPECT_EQ(input.at("dims"), output.at("dims"));
    for (const auto* tensor : {&input, &output}) {
      const auto dtype = tensor->at("data_type").get<uint32_t>();
      EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
      EXPECT_EQ(tensor->at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    }
  }
  const auto scalar = [](const Json& node, const char* name) { return node.at("scalar_params").at(name).begin().value(); };
  const auto assert_tensor = [&](const std::string& name, const std::vector<int64_t>& shape) {
    ASSERT_TRUE(tensors.contains(name));
    EXPECT_EQ(tensors.at(name).at("dims"), Json(shape));
  };
  const size_t dirs = std::string(s.direction) == "bidirectional" ? 2 : 1;
  size_t graph_inputs = 0;
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    if (it.value().at("type") == QNN_TENSOR_TYPE_APP_WRITE) ++graph_inputs;
    const auto dtype = it.value().at("data_type").get<uint32_t>();
    if (dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16) {
      EXPECT_EQ(it.value().at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    }
  }
  EXPECT_EQ(graph_inputs, 3u + static_cast<size_t>(s.bias) + static_cast<size_t>(s.initial_h) + static_cast<size_t>(s.reset));
  for (const char* name : {"X", "W", "R", "B", "initial_h"}) {
    if ((std::string(name) == "B" && !s.bias) || (std::string(name) == "initial_h" && !s.initial_h)) continue;
    ASSERT_NO_FATAL_FAILURE(assert_tensor(name, MakeStatefulGruInput(s, name).GetShape()));
    EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at(name).at("data_type"), s.kind != StatefulGruDataKind::Fp32 && std::string(name) == "B"
                                                    ? QNN_DATATYPE_SFIXED_POINT_32
                                                    : QNN_DATATYPE_FLOAT_32);
  }
  // Slices, Reshape and Concat copy the numeric domain along their actual edges.
  for (const auto& node : nodes) {
    if (node.at("type") != QNN_OP_STRIDED_SLICE && node.at("type") != QNN_OP_RESHAPE && node.at("type") != QNN_OP_CONCAT) continue;
    ASSERT_EQ(node.at("output_names").size(), 1u);
    const auto& output = tensors.at(node.at("output_names").at(0).get<std::string>());
    for (const auto& name : node.at("input_names")) {
      const auto& input = tensors.at(name.get<std::string>());
      EXPECT_EQ(input.at("data_type"), output.at("data_type"));
      EXPECT_EQ(input.at("quant_params"), output.at("quant_params"));
    }
  }
  ASSERT_EQ(grus.size(), dirs);  // One multi-time-step node, never sequence-length unrolling.
  std::map<size_t, const Json*> direction_nodes;
  for (const auto* gru : grus) {
    ASSERT_EQ(gru->at("input_names").size(), 15u);
    ASSERT_EQ(gru->at("output_names").size(), 2u);
    const auto direction = scalar(*gru, QNN_OP_GRU_PARAM_DIRECTION);
    EXPECT_TRUE(direction == QNN_OP_GRU_DIRECTION_FORWARD || direction == QNN_OP_GRU_DIRECTION_REVERSE);
    const size_t dir = direction == QNN_OP_GRU_DIRECTION_REVERSE ? 1 : 0;
    EXPECT_TRUE(direction_nodes.emplace(dir, gru).second);
    EXPECT_EQ(scalar(*gru, QNN_OP_GRU_PARAM_LINEAR_BEFORE_RESET), s.linear_before_reset);
    EXPECT_EQ(scalar(*gru, QNN_OP_GRU_PARAM_TIME_MAJOR), 1);
    const auto input = [&](size_t slot) { return gru->at("input_names").at(slot).get<std::string>(); };
    EXPECT_EQ(source(input(0), true), "X");
    assert_tensor(input(0), {s.sequence, s.batch, s.input});
    // Static JSON tensors contain params_count, not their raw client bytes.
    // The common Component/direct Snapshot buffer assertion owns byte0.
    const auto reset_name = input(14);
    const auto& reset = tensors.at(reset_name);
    EXPECT_EQ(reset.at("data_type"), QNN_DATATYPE_BOOL_8);
    EXPECT_EQ(reset.at("dims"), (Json{1}));
    EXPECT_EQ(reset.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    if (s.reset) {
      EXPECT_EQ(reset_name, "sgru_reset");
      EXPECT_EQ(reset.at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    } else {
      EXPECT_EQ(reset.at("type"), QNN_TENSOR_TYPE_STATIC);
      EXPECT_EQ(reset.at("params_count"), "1");
    }
    EXPECT_EQ(producers.count(reset_name), 0u);  // Raw BOOL reset is never quantized/dequantized.
    for (size_t slot = 1; slot <= 12; ++slot) {
      const auto name = source(input(slot));
      if (slot >= 7 && !s.bias) {
        EXPECT_EQ(input(slot), input(7));
        EXPECT_EQ(tensors.at(name).at("type"), QNN_TENSOR_TYPE_STATIC);
        assert_tensor(name, {s.hidden});
        continue;
      }
      ASSERT_NE(producers.find(name), producers.end());
      const auto& slice = *producers.at(name);
      EXPECT_EQ(slice.at("type"), QNN_OP_STRIDED_SLICE);
      ASSERT_EQ(slice.at("input_names").size(), 1u);
      const bool weight = slot <= 3, recurrent = slot <= 6 && !weight;
      EXPECT_EQ(source(slice.at("input_names").at(0).get<std::string>(), true), weight ? "W" : recurrent ? "R"
                                                                                                         : "B");
      const size_t gate = weight ? slot - 1 : recurrent ? slot - 4
                                                        : slot - 7;
      Json expected = {{dir, dir + 1, 1}, {gate * s.hidden, (gate + 1) * s.hidden, 1}};
      if (slot <= 6) expected.push_back({0, weight ? s.input : s.hidden, 1});
      const auto& ranges = slice.at("tensor_params").at(QNN_OP_STRIDED_SLICE_PARAM_RANGES);
      ASSERT_EQ(ranges.size(), 1u);
      EXPECT_EQ(ranges.begin().value().at("data"), expected);
      EXPECT_EQ(scalar(slice, QNN_OP_STRIDED_SLICE_PARAM_SHRINK_AXES), 1);
      assert_tensor(name, slot <= 6 ? std::vector<int64_t>{s.hidden, weight ? s.input : s.hidden} : std::vector<int64_t>{s.hidden});
    }
    const auto hidden = source(input(13));
    assert_tensor(hidden, {1, s.batch, s.hidden});
    if (!s.initial_h)
      EXPECT_EQ(tensors.at(hidden).at("type"), QNN_TENSOR_TYPE_STATIC);
    else if (dirs == 1)
      EXPECT_EQ(source(hidden, true), "initial_h");
    else {
      ASSERT_NE(producers.find(hidden), producers.end());
      const auto& slice = *producers.at(hidden);
      EXPECT_EQ(slice.at("type"), QNN_OP_STRIDED_SLICE);
      EXPECT_EQ(source(slice.at("input_names").at(0).get<std::string>(), true), "initial_h");
      EXPECT_EQ(slice.at("tensor_params").at(QNN_OP_STRIDED_SLICE_PARAM_RANGES).begin().value().at("data"),
                (Json{{dir, dir + 1, 1}, {0, s.batch, 1}, {0, s.hidden, 1}}));
    }
    assert_tensor(gru->at("output_names").at(0).get<std::string>(), {s.sequence, s.batch, s.hidden});
    assert_tensor(gru->at("output_names").at(1).get<std::string>(), {1, s.batch, s.hidden});
    const bool native = s.kind != StatefulGruDataKind::Fp32 && !(s.kind == StatefulGruDataKind::QDQU8 && (s.linear_before_reset == 0 || !s.y || !s.yh));
    // Both internal Gru outputs use the same native/fallback numeric domain as X.
    for (const auto& name : gru->at("output_names")) {
      const auto& tensor = tensors.at(name.get<std::string>());
      const auto dtype = tensor.at("data_type").get<uint32_t>();
      if (native)
        EXPECT_EQ(dtype, s.kind == StatefulGruDataKind::QDQU8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16);
      else {
        EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
        EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
      }
    }
    for (size_t slot = 0; slot < 14; ++slot) {
      const auto& tensor = tensors.at(input(slot));
      const auto dtype = tensor.at("data_type").get<uint32_t>();
      if (native)
        EXPECT_EQ(dtype, slot >= 7 && slot <= 12 ? QNN_DATATYPE_SFIXED_POINT_32 : s.kind == StatefulGruDataKind::QDQU8 ? QNN_DATATYPE_UFIXED_POINT_8
                                                                                                                       : QNN_DATATYPE_UFIXED_POINT_16);
      else {
        EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
        EXPECT_EQ(tensor.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
      }
    }
  }
  EXPECT_EQ(direction_nodes.count(0), 1u);
  EXPECT_EQ(direction_nodes.count(1), dirs == 2 ? 1u : 0u);
  size_t graph_outputs = 0, y_outputs = 0, yh_outputs = 0;
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    if (it.value().at("type") != QNN_TENSOR_TYPE_APP_READ) continue;
    ++graph_outputs;
    EXPECT_EQ(it.value().at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(it.value().at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
    const auto root = source(it.key(), true);
    ASSERT_NE(producers.find(root), producers.end());
    const auto& producer = *producers.at(root);
    const bool is_y = it.value().at("dims").size() == 4;
    is_y ? ++y_outputs : ++yh_outputs;
    EXPECT_EQ(it.value().at("dims"), (is_y ? Json{s.sequence, dirs, s.batch, s.hidden} : Json{dirs, s.batch, s.hidden}));
    EXPECT_TRUE(is_y ? s.y : s.yh);
    if (dirs == 2) {
      EXPECT_EQ(producer.at("type"), QNN_OP_CONCAT);
      EXPECT_EQ(scalar(producer, QNN_OP_CONCAT_PARAM_AXIS), is_y ? 1 : 0);
      ASSERT_EQ(producer.at("input_names").size(), 2u);
      for (size_t dir = 0; dir < dirs; ++dir) {
        auto edge = source(producer.at("input_names").at(dir).get<std::string>());
        if (is_y) {
          ASSERT_NE(producers.find(edge), producers.end());
          const auto& reshape = *producers.at(edge);
          EXPECT_EQ(reshape.at("type"), QNN_OP_RESHAPE);
          ASSERT_EQ(reshape.at("input_names").size(), 1u);
          assert_tensor(edge, {s.sequence, 1, s.batch, s.hidden});
          edge = source(reshape.at("input_names").at(0).get<std::string>());
        }
        EXPECT_EQ(edge, direction_nodes.at(dir)->at("output_names").at(is_y ? 0 : 1));
      }
    } else if (is_y) {
      EXPECT_EQ(producer.at("type"), QNN_OP_RESHAPE);
      ASSERT_EQ(producer.at("input_names").size(), 1u);
      EXPECT_EQ(source(producer.at("input_names").at(0).get<std::string>()), grus[0]->at("output_names").at(0));
    } else
      EXPECT_EQ(root, grus[0]->at("output_names").at(1));
  }
  EXPECT_EQ(graph_outputs, static_cast<size_t>(s.y) + static_cast<size_t>(s.yh));
  EXPECT_EQ(y_outputs, static_cast<size_t>(s.y));
  EXPECT_EQ(yh_outputs, static_cast<size_t>(s.yh));
}
inline void AssertStatefulGruQDQGraph(const nlohmann::json& graph, const StatefulGruSpec& s) {
  ASSERT_NO_FATAL_FAILURE(AssertStatefulGruGraph(graph, s));
  const auto u8 = s.kind == StatefulGruDataKind::QDQU8;
  const auto x = MakeStatefulGruInput(s, "X");
  const auto qp8 = GetTestInputQuantParams<uint8_t>(x);
  const auto qp16 = GetTestInputQuantParams<uint16_t>(x);
  const auto scale = u8 ? qp8.scale : qp16.scale;
  const auto zp = u8 ? static_cast<int32_t>(qp8.zero_point) : static_cast<int32_t>(qp16.zero_point);
  size_t quantized = 0, dequantizers = 0;
  for (const auto& node : graph.at("graph").at("nodes")) dequantizers += node.at("type") == QNN_OP_DEQUANTIZE;
  for (const auto& tensor : graph.at("graph").at("tensors")) {
    const auto dtype = tensor.at("data_type").get<uint32_t>();
    if (dtype != QNN_DATATYPE_UFIXED_POINT_8 && dtype != QNN_DATATYPE_UFIXED_POINT_16 && dtype != QNN_DATATYPE_SFIXED_POINT_32) continue;
    ++quantized;
    const auto& params = tensor.at("quant_params");
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), dtype == QNN_DATATYPE_SFIXED_POINT_32 ? scale * scale : scale);
    EXPECT_EQ(params.at("scale_offset").at("offset"), dtype == QNN_DATATYPE_SFIXED_POINT_32 ? 0 : -zp);
  }
  EXPECT_GT(quantized, 0u);
  const bool fallback = u8 && (s.linear_before_reset == 0 || !s.y || !s.yh);
  EXPECT_EQ(dequantizers, fallback ? 3u + static_cast<size_t>(s.bias) + static_cast<size_t>(s.initial_h) +
                                         static_cast<size_t>(s.y) + static_cast<size_t>(s.yh)
                                   : static_cast<size_t>(s.y) + static_cast<size_t>(s.yh));
  size_t quantizers = 0;
  const auto& tensors = graph.at("graph").at("tensors");
  for (const auto& node : graph.at("graph").at("nodes")) {
    const bool quantize = node.at("type") == QNN_OP_QUANTIZE;
    const bool dequantize = node.at("type") == QNN_OP_DEQUANTIZE;
    if (!quantize && !dequantize) continue;
    quantizers += quantize;
    ASSERT_EQ(node.at("input_names").size(), 1u);
    ASSERT_EQ(node.at("output_names").size(), 1u);
    const auto& input = tensors.at(node.at("input_names").at(0).get<std::string>());
    const auto& output = tensors.at(node.at("output_names").at(0).get<std::string>());
    EXPECT_EQ(input.at("dims"), output.at("dims"));
    const auto& fixed = quantize ? output : input;
    const auto& floating = quantize ? input : output;
    const auto dtype = fixed.at("data_type").get<uint32_t>();
    EXPECT_TRUE(dtype == (u8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16) ||
                (dequantize && dtype == QNN_DATATYPE_SFIXED_POINT_32));
    const auto float_dtype = floating.at("data_type").get<uint32_t>();
    EXPECT_TRUE(float_dtype == QNN_DATATYPE_FLOAT_32 || float_dtype == QNN_DATATYPE_BFLOAT_16);
    EXPECT_EQ(floating.at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
  }
  // Native Gru outputs already use the selected fixed-point domain; only the
  // floating-point fallback needs additional output Quantize nodes.
  EXPECT_EQ(quantizers, 3u + static_cast<size_t>(s.initial_h) +
                            (fallback ? static_cast<size_t>(s.y) + static_cast<size_t>(s.yh) : 0u));
}
}  // namespace onnxruntime::test
