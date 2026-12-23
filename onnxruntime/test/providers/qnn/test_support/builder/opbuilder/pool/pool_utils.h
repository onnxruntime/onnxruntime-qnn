// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/averagepool_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/globalmaxpool_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/maxpool_specs.h"
#include "test/providers/qnn/test_support/qnn_graph_assertions.h"

namespace onnxruntime::test {

inline TestInputDef<float> MakePoolInput(const std::vector<int64_t>& shape, bool random,
                                         float min, float max) {
  if (random) return TestInputDef<float>(shape, false, min, max);
  const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<>{});
  return TestInputDef<float>(shape, false, GetFloatDataInRange(min, max, count));
}

inline TestInputDef<float> MakeAveragePoolInput(const AveragePoolSpec& spec) {
  if (!spec.use_random_input && !spec.input_data.empty()) {
    return TestInputDef<float>(spec.input_shape, false, spec.input_data);
  }
  return MakePoolInput(spec.input_shape, spec.use_random_input, spec.input_min, spec.input_max);
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeAveragePoolAttributes(const AveragePoolSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
  if (!spec.kernel_shape.empty()) attrs.push_back(MakeAttribute("kernel_shape", spec.kernel_shape));
  if (!spec.strides.empty()) attrs.push_back(MakeAttribute("strides", spec.strides));
  if (!spec.pads.empty()) attrs.push_back(MakeAttribute("pads", spec.pads));
  if (spec.count_include_pad != 0) attrs.push_back(MakeAttribute("count_include_pad", spec.count_include_pad));
  if (std::string_view(spec.auto_pad) != "NOTSET") attrs.push_back(MakeAttribute("auto_pad", spec.auto_pad));
  return attrs;
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeMaxPoolAttributes(const MaxPoolSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
  attrs.push_back(MakeAttribute("kernel_shape", spec.kernel_shape));
  attrs.push_back(MakeAttribute("strides", spec.strides));
  if (!spec.pads.empty()) attrs.push_back(MakeAttribute("pads", spec.pads));
  attrs.push_back(MakeAttribute("ceil_mode", spec.ceil_mode));
  attrs.push_back(MakeAttribute("auto_pad", spec.auto_pad));
  return attrs;
}

inline TestInputDef<float> MakeMaxPoolInput(const MaxPoolSpec& spec) {
  return MakePoolInput(spec.input_shape, spec.use_random_input, -10.0f, 10.0f);
}

inline TestInputDef<float> MakeGlobalMaxPoolInput(const GlobalMaxPoolSpec& spec) {
  return MakePoolInput(spec.input_shape, spec.use_random_input, -10.0f, 10.0f);
}

inline GetTestModelFn BuildAveragePoolFp32Model(const AveragePoolSpec& spec) {
  return BuildOpTestCase<float>("averagepool", spec.op_type, {MakeAveragePoolInput(spec)}, {}, MakeAveragePoolAttributes(spec));
}

inline GetTestModelFn BuildMaxPoolFp32Model(const MaxPoolSpec& spec) {
  return BuildOpTestCase<float>("maxpool", "MaxPool", {MakeMaxPoolInput(spec)}, {}, MakeMaxPoolAttributes(spec));
}

inline GetTestModelFn BuildGlobalMaxPoolFp32Model(const GlobalMaxPoolSpec& spec) {
  return BuildOpTestCase<float>("globalmaxpool", "GlobalMaxPool", {MakeGlobalMaxPoolInput(spec)}, {}, {});
}

struct PoolQuantization {
  Qnn_DataType_t dtype;
  float scale;
  int32_t offset;
};

template <typename QuantType>
PoolQuantization MakePoolQuantization(const QuantParams<QuantType>& params) {
  static_assert(std::is_same_v<QuantType, uint8_t> || std::is_same_v<QuantType, uint16_t>);
  constexpr auto dtype = std::is_same_v<QuantType, uint8_t> ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UFIXED_POINT_16;
  return {dtype, params.scale, -static_cast<int32_t>(params.zero_point)};
}

inline GetTestQDQModelFn<uint8_t> BuildAveragePoolQDQModel(
    const AveragePoolSpec& spec, std::optional<PoolQuantization>& output) {
  auto build = BuildQDQOpTestCase<uint8_t>("averagepool", spec.op_type, {MakeAveragePoolInput(spec)}, {}, MakeAveragePoolAttributes(spec));
  return [build = std::move(build), &output](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& qparams) {
    ASSERT_EQ(qparams.size(), 1u);
    output = MakePoolQuantization(qparams.front());
    build(builder, qparams);
  };
}

template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildMaxPoolFamilyQDQModel(
    TestInputDef<float> input, bool use_contrib_qdq,
    const char* node, const char* op, std::vector<ONNX_NAMESPACE::AttributeProto> attrs) {
  return [input = std::move(input), use_contrib_qdq, node, op, attrs = std::move(attrs)](
             ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output) {
    ASSERT_EQ(output.size(), 1u);
    MakeTestInput(builder, "input", input);
    const auto qparams = GetTestInputQuantParams<QuantType>(input);
    const auto qdq = AddQDQNodePair<QuantType>(builder, "qdq_in", "input", qparams.scale, qparams.zero_point, use_contrib_qdq);
    if (attrs.empty()) {
      builder.AddNode(node, op, {qdq}, {"pool_out"});
    } else {
      builder.AddNode(node, op, {qdq}, {"pool_out"}, "", attrs);
    }
    output.front() = qparams;
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "pool_out", qparams.scale, qparams.zero_point, use_contrib_qdq);
  };
}

template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildMaxPoolQDQModel(const MaxPoolSpec& spec) {
  return BuildMaxPoolFamilyQDQModel<QuantType>(MakeMaxPoolInput(spec), spec.use_contrib_qdq,
                                               "maxpool", "MaxPool", MakeMaxPoolAttributes(spec));
}

template <typename QuantType>
GetTestQDQModelFn<QuantType> BuildGlobalMaxPoolQDQModel(const GlobalMaxPoolSpec& spec) {
  return BuildMaxPoolFamilyQDQModel<QuantType>(MakeGlobalMaxPoolInput(spec), spec.use_contrib_qdq,
                                               "globalmaxpool", "GlobalMaxPool", {});
}

inline ProviderOptions MakePoolProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

struct PoolGraphContract {
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::vector<int64_t> filter;
  std::vector<int64_t> strides;
  std::vector<std::array<int64_t, 2>> padding;
  bool average;
  bool ceil;
  bool count_pad;
};

// Calculate expected dimensions from ONNX pooling semantics. Do not use the
// session graph's dimensions to derive the padding we expect it to emit.
inline PoolGraphContract MakePoolGraphContract(
    const std::vector<int64_t>& input, std::vector<int64_t> kernel, std::vector<int64_t> strides,
    const std::vector<int64_t>& pads, std::string_view auto_pad, bool average, bool global, bool ceil, bool count_pad) {
  const size_t spatial_rank = input.size() - 2;
  if (global) kernel.assign(input.begin() + 2, input.end());
  if (global) strides = kernel;
  if (strides.empty()) strides.assign(spatial_rank, 1);
  PoolGraphContract expected{input, input, std::move(kernel), std::move(strides), {}, average, ceil, count_pad};
  for (size_t i = 0; i < spatial_rank; ++i) {
    const auto length = input[i + 2];
    const auto window = expected.filter[i];
    const auto stride = expected.strides[i];
    int64_t before = pads.empty() || auto_pad == "VALID" ? 0 : pads[i];
    int64_t after = pads.empty() || auto_pad == "VALID" ? 0 : pads[i + spatial_rank];
    int64_t output;
    if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
      output = (length + stride - 1) / stride;
      const auto total = std::max<int64_t>(0, (output - 1) * stride + window - length);
      before = (total + (auto_pad == "SAME_LOWER" ? 1 : 0)) / 2;
      after = total - before;
    } else {
      output = (length + before + after - window + (ceil ? stride - 1 : 0)) / stride + 1;
      if (ceil && (output - 1) * stride >= length + before) --output;
    }
    expected.output_shape[i + 2] = output;
    expected.padding.push_back({before, after});
  }
  if (spatial_rank == 1) {
    expected.filter.insert(expected.filter.begin(), 1);
    expected.strides.insert(expected.strides.begin(), 1);
    expected.padding.insert(expected.padding.begin(), std::array<int64_t, 2>{0, 0});
  }
  return expected;
}

inline PoolGraphContract MakePoolGraphContract(const AveragePoolSpec& spec) {
  return MakePoolGraphContract(spec.input_shape, spec.kernel_shape, spec.strides, spec.pads, spec.auto_pad,
                               true, std::string_view(spec.op_type) == "GlobalAveragePool", false, spec.count_include_pad != 0);
}

inline PoolGraphContract MakePoolGraphContract(const MaxPoolSpec& spec) {
  return MakePoolGraphContract(spec.input_shape, spec.kernel_shape, spec.strides, spec.pads, spec.auto_pad,
                               false, false, spec.ceil_mode != 0, false);
}

inline PoolGraphContract MakePoolGraphContract(const GlobalMaxPoolSpec& spec) {
  return MakePoolGraphContract(spec.input_shape, {}, {}, {}, "NOTSET", false, true, false, false);
}

inline void AssertPoolTensor(const nlohmann::json& tensor, const std::vector<int64_t>& shape,
                             const std::optional<PoolQuantization>& expected) {
  AssertQnnGraphTensor(tensor, shape, expected ? expected->dtype : QNN_DATATYPE_FLOAT_32);
  const auto& params = tensor.at("quant_params");
  if (expected) {
    ASSERT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
    ASSERT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
    EXPECT_FLOAT_EQ(params.at("scale_offset").at("scale").get<float>(), expected->scale);
    EXPECT_EQ(params.at("scale_offset").at("offset"), expected->offset);
  } else {
    EXPECT_EQ(params.at("definition"), QNN_DEFINITION_UNDEFINED);
    EXPECT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_UNDEFINED);
  }
}

template <typename Values>
void AssertPoolTensorParameter(const nlohmann::json& node, const char* parameter,
                               const std::vector<int64_t>& shape, const Values& values) {
  const auto& entries = node.at("tensor_params").at(parameter);
  ASSERT_EQ(entries.size(), 1u) << parameter;
  const auto it = entries.begin();
  const auto& tensor = it.value();
  AssertQnnGraphTensor(tensor, shape, QNN_DATATYPE_UINT_32);
  EXPECT_EQ(tensor.at("type"), QNN_TENSOR_TYPE_STATIC);
  EXPECT_EQ(tensor.at("data"), nlohmann::json(values)) << parameter;
}

// Walk from the pool in both directions. Track the nodes so a disconnected
// node cannot stand in for a missing step or a step already used by the walk.
inline void AssertPoolBoundary(const nlohmann::json& graph, std::string name, bool input,
                               const std::vector<int64_t>& nchw, const std::optional<PoolQuantization>& qparams,
                               std::set<const nlohmann::json*>& visited) {
  std::vector<int64_t> channels_last{nchw.front()};
  channels_last.insert(channels_last.end(), nchw.begin() + 2, nchw.end());
  channels_last.push_back(nchw[1]);
  auto pool_shape = channels_last;
  if (nchw.size() == 3) pool_shape.insert(pool_shape.begin() + 1, 1);
  const auto& tensors = graph.at("tensors");
  ASSERT_NO_FATAL_FAILURE(AssertPoolTensor(tensors.at(name), pool_shape, qparams));

  const auto walk = [&](const char* type) -> const nlohmann::json* {
    const char* near_edge = input ? "output_names" : "input_names";
    const char* far_edge = input ? "input_names" : "output_names";
    const nlohmann::json* found = nullptr;
    for (const auto& node : graph.at("nodes")) {
      const auto& names = node.at(near_edge);
      if (std::find(names.begin(), names.end(), name) != names.end()) {
        if (found || names.size() != 1u || node.at("type") != type || node.at(far_edge).size() != 1u) return nullptr;
        found = &node;
      }
    }
    if (!found || !visited.insert(found).second) return nullptr;
    name = found->at(far_edge)[0].get<std::string>();
    return found;
  };

  if (nchw.size() == 3) {
    ASSERT_NE(walk("Reshape"), nullptr);
    ASSERT_NO_FATAL_FAILURE(AssertPoolTensor(tensors.at(name), channels_last, qparams));
  }
  const auto* transpose = walk("Transpose");
  ASSERT_NE(transpose, nullptr);
  std::vector<int64_t> perm{0};
  if (!input) perm.push_back(static_cast<int64_t>(nchw.size() - 1));
  for (size_t i = 2; i < nchw.size(); ++i) perm.push_back(static_cast<int64_t>(input ? i : i - 1));
  if (input) perm.push_back(1);
  ASSERT_NO_FATAL_FAILURE(AssertPoolTensorParameter(*transpose, "perm", {static_cast<int64_t>(perm.size())}, perm));
  ASSERT_NO_FATAL_FAILURE(AssertPoolTensor(tensors.at(name), nchw, qparams));
  if (qparams) {
    ASSERT_NE(walk(input ? "Quantize" : "Dequantize"), nullptr);
    ASSERT_NO_FATAL_FAILURE(AssertPoolTensor(tensors.at(name), nchw, std::nullopt));
  }
  EXPECT_EQ(tensors.at(name).at("type"), input ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ);
}

inline void AssertPoolGraph(const nlohmann::json& json, const PoolGraphContract& expected,
                            const std::optional<PoolQuantization>& input = {},
                            const std::optional<PoolQuantization>& output = {}) {
  ASSERT_EQ(input.has_value(), output.has_value());
  const auto& graph = json.at("graph");
  const auto& nodes = graph.at("nodes");
  const bool is_3d = expected.input_shape.size() == 5;
  const char* type = expected.average ? (is_3d ? "PoolAvg3d" : "PoolAvg2d") : (is_3d ? "PoolMax3d" : "PoolMax2d");
  const nlohmann::json* pool = nullptr;
  for (const auto& node : nodes) {
    if (node.at("type") == type) {
      ASSERT_EQ(pool, nullptr);
      pool = &node;
    }
  }
  ASSERT_NE(pool, nullptr) << type;
  EXPECT_EQ(nodes.size(), 3u + (expected.input_shape.size() == 3 ? 2u : 0u) + (input ? 2u : 0u));
  ASSERT_EQ(pool->at("input_names").size(), 1u);
  ASSERT_EQ(pool->at("output_names").size(), 1u);
  const auto rank = static_cast<int64_t>(expected.filter.size());
  ASSERT_NO_FATAL_FAILURE(AssertPoolTensorParameter(*pool, "filter_size", {rank}, expected.filter));
  ASSERT_NO_FATAL_FAILURE(AssertPoolTensorParameter(*pool, "stride", {rank}, expected.strides));
  ASSERT_NO_FATAL_FAILURE(AssertPoolTensorParameter(*pool, "pad_amount", {rank, 2}, expected.padding));
  const auto& scalars = pool->at("scalar_params");
  if (expected.ceil) {
    EXPECT_EQ(scalars.at("rounding_mode").at(std::to_string(QNN_DATATYPE_UINT_32)), 1);
  } else {
    EXPECT_FALSE(scalars.contains("rounding_mode"));
  }
  if (expected.average) {
    EXPECT_EQ(scalars.at("count_pad_for_edges").at(std::to_string(QNN_DATATYPE_BOOL_8)), expected.count_pad ? 1 : 0);
  } else {
    EXPECT_FALSE(scalars.contains("count_pad_for_edges"));
  }
  std::set<const nlohmann::json*> visited{pool};
  ASSERT_NO_FATAL_FAILURE(AssertPoolBoundary(graph, pool->at("input_names")[0].get<std::string>(), true, expected.input_shape, input, visited));
  ASSERT_NO_FATAL_FAILURE(AssertPoolBoundary(graph, pool->at("output_names")[0].get<std::string>(), false, expected.output_shape, output, visited));
  EXPECT_EQ(visited.size(), nodes.size());
  const auto& tensors = graph.at("tensors");
  for (const auto type : {QNN_TENSOR_TYPE_APP_WRITE, QNN_TENSOR_TYPE_APP_READ}) {
    EXPECT_EQ(std::count_if(tensors.begin(), tensors.end(), [type](const auto& tensor) {
                return tensor.at("type") == type;
              }),
              1)
        << "Expected exactly one graph tensor of type " << type;
  }
}

// The numerical helpers can redirect dumps to the diagnostics directory.
// Read only the current session's graph, leaving existing diagnostics intact.
class PoolAccuracyGraph {
 public:
  explicit PoolAccuracyGraph(ProviderOptions& options) {
    directory_ = QNNTestEnvironment::GetInstance().dump_json() ? QNNTestEnvironment::GetInstance().CreateTestcaseDirs() : staging_.path();
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
      if (IsGraphDump(entry)) before_.emplace(entry.path(), entry.last_write_time());
    }
    options["dump_json_qnn_graph"] = "1";
    options["json_qnn_graph_dir"] = directory_.string();
  }

  void AssertGraph(const PoolGraphContract& expected, const std::optional<PoolQuantization>& input = {},
                   const std::optional<PoolQuantization>& output = {}) const {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
      if (!IsGraphDump(entry)) continue;
      const auto previous = before_.find(entry.path());
      if (previous == before_.end() || previous->second != entry.last_write_time()) dumps.push_back(entry.path());
    }
    ASSERT_EQ(dumps.size(), 1u) << directory_;
    std::ifstream stream(dumps.front());
    ASSERT_TRUE(stream.is_open()) << dumps.front();
    const auto graph = nlohmann::json::parse(stream, nullptr, false);
    ASSERT_FALSE(graph.is_discarded()) << dumps.front();
    AssertPoolGraph(graph, expected, input, output);
  }

 private:
  static bool IsGraphDump(const std::filesystem::directory_entry& entry) {
    return entry.is_regular_file() && entry.path().extension() == ".json" &&
           entry.path().filename().string().find("_tensor_log.") == std::string::npos;
  }

  QnnScopedTempDir staging_;
  std::filesystem::path directory_;
  std::map<std::filesystem::path, std::filesystem::file_time_type> before_;
};

inline void AssertPoolSingleQnnSubgraph(const Ort::Session& session) {
  size_t count = 0;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    if (subgraph.GetEpName() == kQnnExecutionProvider) ++count;
  }
  EXPECT_EQ(count, 1u) << "Expected one fused QNN subgraph for rank-3 FP32 Pool.";
}

inline void RunPoolFp32Accuracy(const GetTestModelFn& build, const PoolGraphContract& expected,
                                bool expect_single_qnn_subgraph) {
  auto options = MakePoolProviderOptions();
  const PoolAccuracyGraph graph(options);
  std::function<void(const Ort::Session&)> check = [&](const Ort::Session& session) {
    if (expect_single_qnn_subgraph) AssertPoolSingleQnnSubgraph(session);
    graph.AssertGraph(expected);
  };
  EPVerificationParams verification{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-5f)};
  verification.graph_verifier = &check;
  RunQnnModelTest(build, options, 18, verification);
}

template <typename QuantType>
void RunPoolQDQAccuracy(const GetTestModelFn& build_fp32, const GetTestQDQModelFn<QuantType>& build_qdq,
                        const PoolGraphContract& expected, const PoolQuantization& input,
                        const std::optional<PoolQuantization>& output, QDQTolerance tolerance = {}) {
  auto options = MakePoolProviderOptions();
  const PoolAccuracyGraph graph(options);
  std::function<void(const Ort::Session&)> check = [&](const Ort::Session&) {
    ASSERT_TRUE(output.has_value());
    graph.AssertGraph(expected, input, output);
  };
  TestQDQModelAccuracy(build_fp32, build_qdq, options, 18, ExpectedEPNodeAssignment::All,
                       tolerance, ORT_LOGGING_LEVEL_ERROR, "", {}, std::nullopt, &check);
}

}  // namespace onnxruntime::test
