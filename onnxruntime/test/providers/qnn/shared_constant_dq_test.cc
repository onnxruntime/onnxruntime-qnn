// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <gsl/gsl>

// Protobuf headers trip -Wshorten-64-to-32 under clang.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#endif
#include <onnx/onnx_pb.h>
#ifdef __clang__
#pragma clang diagnostic pop
#endif

#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

// One constant initializer read by several DequantizeLinear nodes must keep each node's quantization parameters.

namespace {

using ONNX_NAMESPACE::AttributeProto;
using ONNX_NAMESPACE::GraphProto;

// Graph optimizations stay off so that ORT cannot fold or rewrite the DequantizeLinear nodes under test.
void RunSharedConstantTest(const GetTestModelFn& f32_fn, const GetTestQDQModelFn<uint8_t>& qdq_fn,
                           const ProviderOptions& provider_options, int opset) {
  TestQDQModelAccuracy<uint8_t>(f32_fn, qdq_fn, provider_options, opset, ExpectedEPNodeAssignment::All,
                                QDQTolerance(0.02f), OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                /*qnn_ctx_model_path=*/"", /*session_option_pairs=*/{},
                                GraphOptimizationLevel::ORT_DISABLE_ALL);
}

}  // namespace

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

namespace {

ProviderOptions GetHtpOptions(const std::filesystem::path& json_dir) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  provider_options["offload_graph_io_quantization"] = "0";
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_dir.string();
  return provider_options;
}

std::filesystem::path MakeJsonDir(const std::string& name) {
  const std::filesystem::path json_dir = name;
  std::filesystem::remove_all(json_dir);
  std::filesystem::create_directory(json_dir);
  return json_dir;
}

// Both nodes of type `op` must exist in the QNN graph and read different constant tensors.
void RunDistinctParamsTest(const std::string& test_name, const GetTestModelFn& f32_fn,
                           const GetTestQDQModelFn<uint8_t>& qdq_fn, int opset, const std::string& op) {
  const std::filesystem::path json_dir = MakeJsonDir(test_name);
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  RunSharedConstantTest(f32_fn, qdq_fn, GetHtpOptions(json_dir), opset);
  if (::testing::Test::IsSkipped()) {
    return;
  }

  AssertOpInQnnGraph(json_dir, op, 2);
  AssertNodeInputsDistinctInQnnGraph(json_dir, op, /*input_index=*/1);
}

// Q -> DQ on the graph output, so that the preceding op forms a QDQ node group.
void AddQdqOutput(ModelTestBuilder& builder, const std::string& tag, const std::string& input,
                  const QuantParams<uint8_t>& qparams) {
  builder.AddQuantizeLinearNode<uint8_t>("q_y_" + tag, input, qparams.scale, qparams.zero_point, "y_q_" + tag);
  builder.AddDequantizeLinearNode<uint8_t>("dq_y_" + tag, "y_q_" + tag, qparams.scale, qparams.zero_point,
                                           "y_" + tag);
}

struct ScalarDq {
  float scale;
  uint8_t zero_point;
};

std::vector<float> ScalarMulInput() {
  std::vector<float> data(256);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i) / 255.0f;
  return data;
}

GetTestModelFn BuildF32ScalarMul(uint8_t code, ScalarDq a, ScalarDq b) {
  return [code, a, b](ModelTestBuilder& builder) {
    builder.MakeInput<float>("x", {1, 1, 16, 16}, ScalarMulInput());
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");

    for (const auto& [tag, dq] : {std::pair<std::string, ScalarDq>{"a", a}, {"b", b}}) {
      const float value = static_cast<float>(code - dq.zero_point) * dq.scale;
      builder.MakeScalarInitializer<float>("c_" + tag, value);
      builder.AddNode("mul_" + tag, "Mul", {"x", "c_" + tag}, {"y_" + tag});
    }
  };
}

// `b_first` adds branch b's nodes first, so it is translated first; the output order does not change.
GetTestQDQModelFn<uint8_t> BuildQdqScalarMul(uint8_t code, ScalarDq a, ScalarDq b, bool b_first = false) {
  return [code, a, b, b_first](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    builder.MakeInput<float>("x", {1, 1, 16, 16}, ScalarMulInput());
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");
    builder.MakeScalarInitializer<uint8_t>("c", code);
    builder.AddQuantizeLinearNode<uint8_t>("q_x", "x", 1.0f / 255.0f, 0, "x_q");

    auto add_branch = [&](const std::string& tag, ScalarDq dq, size_t output_index) {
      builder.AddDequantizeLinearNode<uint8_t>("dq_x_" + tag, "x_q", 1.0f / 255.0f, 0, "x_dq_" + tag);
      builder.AddDequantizeLinearNode<uint8_t>("dq_c_" + tag, "c", dq.scale, dq.zero_point, "c_dq_" + tag);
      builder.AddNode("mul_" + tag, "Mul", {"x_dq_" + tag, "c_dq_" + tag}, {"mul_out_" + tag});
      AddQdqOutput(builder, tag, "mul_out_" + tag, output_qparams[output_index]);
    };

    if (b_first) {
      add_branch("b", b, 1);
      add_branch("a", a, 0);
    } else {
      add_branch("a", a, 0);
      add_branch("b", b, 1);
    }
  };
}

std::vector<float> RampData(size_t size) {
  std::vector<float> data(size);
  for (size_t i = 0; i < size; ++i) data[i] = -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(size - 1);
  return data;
}

std::vector<uint8_t> GemmWeightCodes() {
  return {10, 50, 90, 130, 170, 210, 250, 30, 70, 110, 150, 190};
}

GetTestModelFn BuildF32SharedGemmWeight(float scale_a, float scale_b) {
  return [scale_a, scale_b](ModelTestBuilder& builder) {
    builder.MakeInput<float>("x", {2, 4}, RampData(8));
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");

    for (const auto& [tag, scale] : {std::pair<std::string, float>{"a", scale_a}, {"b", scale_b}}) {
      std::vector<float> weight;
      for (uint8_t code : GemmWeightCodes()) weight.push_back(static_cast<float>(code) * scale);
      builder.MakeInitializer<float>("w_" + tag, {3, 4}, weight);
      builder.AddNode("gemm_" + tag, "Gemm", {"x", "w_" + tag}, {"y_" + tag}, "",
                      {builder.MakeScalarAttribute("transB", static_cast<int64_t>(1))});
    }
  };
}

GetTestQDQModelFn<uint8_t> BuildQdqSharedGemmWeight(float scale_a, float scale_b) {
  return [scale_a, scale_b](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    builder.MakeInput<float>("x", {2, 4}, RampData(8));
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");
    builder.MakeInitializer<uint8_t>("w", {3, 4}, GemmWeightCodes());
    builder.AddQuantizeLinearNode<uint8_t>("q_x", "x", 2.0f / 255.0f, 128, "x_q");

    size_t output_index = 0;
    for (const auto& [tag, scale] : {std::pair<std::string, float>{"a", scale_a}, {"b", scale_b}}) {
      builder.AddDequantizeLinearNode<uint8_t>("dq_x_" + tag, "x_q", 2.0f / 255.0f, 128, "x_dq_" + tag);
      builder.AddDequantizeLinearNode<uint8_t>("dq_w_" + tag, "w", scale, 0, "w_dq_" + tag);
      builder.AddNode("gemm_" + tag, "Gemm", {"x_dq_" + tag, "w_dq_" + tag}, {"gemm_out_" + tag}, "",
                      {builder.MakeScalarAttribute("transB", static_cast<int64_t>(1))});
      AddQdqOutput(builder, tag, "gemm_out_" + tag, output_qparams[output_index++]);
    }
  };
}

std::vector<int8_t> ConvWeightCodes() {
  std::vector<int8_t> codes(3 * 2 * 3 * 3);
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<int8_t>(static_cast<int>((i * 37) % 255) - 127);
  return codes;
}

// `scales_*` holds one value (per-tensor) or one value per output channel (per-axis 0).
GetTestModelFn BuildF32SharedConvWeight(std::vector<float> scales_a, std::vector<float> scales_b) {
  return [scales_a, scales_b](ModelTestBuilder& builder) {
    builder.MakeInput<float>("x", {1, 2, 5, 5}, RampData(50));
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");

    const std::vector<int8_t> codes = ConvWeightCodes();
    for (const auto& [tag, scales] : {std::pair<std::string, std::vector<float>>{"a", scales_a}, {"b", scales_b}}) {
      std::vector<float> weight(codes.size());
      for (size_t i = 0; i < codes.size(); ++i) {
        const size_t channel = scales.size() == 1 ? 0 : i / (codes.size() / 3);
        weight[i] = static_cast<float>(codes[i]) * scales[channel];
      }
      builder.MakeInitializer<float>("w_" + tag, {3, 2, 3, 3}, weight);
      builder.AddNode("conv_" + tag, "Conv", {"x", "w_" + tag}, {"y_" + tag});
    }
  };
}

GetTestQDQModelFn<uint8_t> BuildQdqSharedConvWeight(std::vector<float> scales_a, std::vector<float> scales_b) {
  return [scales_a, scales_b](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& output_qparams) {
    builder.MakeInput<float>("x", {1, 2, 5, 5}, RampData(50));
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");
    builder.MakeInitializer<int8_t>("w", {3, 2, 3, 3}, ConvWeightCodes());
    builder.AddQuantizeLinearNode<uint8_t>("q_x", "x", 2.0f / 255.0f, 128, "x_q");

    size_t output_index = 0;
    for (const auto& [tag, scales] : {std::pair<std::string, std::vector<float>>{"a", scales_a}, {"b", scales_b}}) {
      builder.AddDequantizeLinearNode<uint8_t>("dq_x_" + tag, "x_q", 2.0f / 255.0f, 128, "x_dq_" + tag);
      if (scales.size() == 1) {
        builder.AddDequantizeLinearNode<int8_t>("dq_w_" + tag, "w", scales[0], 0, "w_dq_" + tag);
      } else {
        builder.AddDequantizeLinearNode<int8_t>("dq_w_" + tag, "w", scales, std::vector<int8_t>(scales.size(), 0),
                                                "w_dq_" + tag,
                                                {builder.MakeScalarAttribute("axis", static_cast<int64_t>(0))});
      }
      builder.AddNode("conv_" + tag, "Conv", {"x_dq_" + tag, "w_dq_" + tag}, {"conv_out_" + tag});
      AddQdqOutput(builder, tag, "conv_out_" + tag, output_qparams[output_index++]);
    }
  };
}

}  // namespace

// Test one scalar constant dequantized with two scales.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_TwoScales) {
  const ScalarDq a{0.25f / 255.0f, 0};
  const ScalarDq b{0.5f / 255.0f, 0};
  RunDistinctParamsTest("SharedConstantDQ_TwoScales", BuildF32ScalarMul(255, a, b), BuildQdqScalarMul(255, a, b),
                        13, "ElementWiseMultiply");
}

// Same as above with the second scale's branch translated first.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_TwoScales_ReversedOrder) {
  const ScalarDq a{0.25f / 255.0f, 0};
  const ScalarDq b{0.5f / 255.0f, 0};
  RunDistinctParamsTest("SharedConstantDQ_TwoScales_ReversedOrder", BuildF32ScalarMul(255, a, b),
                        BuildQdqScalarMul(255, a, b, /*b_first=*/true), 13, "ElementWiseMultiply");
}

// Test one scalar constant dequantized with one scale and two zero points.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_DifferentZeroPoints) {
  const ScalarDq a{1.0f / 200.0f, 0};
  const ScalarDq b{1.0f / 200.0f, 100};
  RunDistinctParamsTest("SharedConstantDQ_DifferentZeroPoints", BuildF32ScalarMul(200, a, b),
                        BuildQdqScalarMul(200, a, b), 13, "ElementWiseMultiply");
}

// Control: identical params must keep sharing one tensor under the original name.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_SameParams_KeepsOneTensor) {
  const ScalarDq a{0.25f / 255.0f, 0};
  const std::filesystem::path json_dir = MakeJsonDir("SharedConstantDQ_SameParams");
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  RunSharedConstantTest(BuildF32ScalarMul(255, a, a), BuildQdqScalarMul(255, a, a), GetHtpOptions(json_dir), 13);
  if (::testing::Test::IsSkipped()) {
    return;
  }

  AssertOpInQnnGraph(json_dir, "ElementWiseMultiply", 2);
  size_t num_json_files = 0;
  for (const auto& entry : std::filesystem::directory_iterator(json_dir)) {
    if (entry.path().extension() != ".json") continue;
    std::ifstream file(entry.path());
    const std::string json((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    EXPECT_EQ(json.find("__qnn_dq"), std::string::npos) << "Unexpected renamed tensor in " << entry.path();
    ++num_json_files;
  }
  EXPECT_GT(num_json_files, 0u);
}

// Test one Gemm weight dequantized with two scales.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_GemmWeight_TwoScales) {
  RunDistinctParamsTest("SharedConstantDQ_GemmWeight", BuildF32SharedGemmWeight(1.0f / 255.0f, 3.0f / 255.0f),
                        BuildQdqSharedGemmWeight(1.0f / 255.0f, 3.0f / 255.0f), 13, "FullyConnected");
}

// Test one Conv weight dequantized with two per-tensor scales.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_ConvWeight_TwoScales) {
  RunDistinctParamsTest("SharedConstantDQ_ConvWeight", BuildF32SharedConvWeight({0.01f}, {0.03f}),
                        BuildQdqSharedConvWeight({0.01f}, {0.03f}), 13, "Conv2d");
}

// Test one Conv weight dequantized with two sets of per-axis scales.
TEST_F(QnnHTPBackendTests, SharedConstantDQ_PerAxisConvWeight) {
  const std::vector<float> scales_a{0.01f, 0.02f, 0.005f};
  const std::vector<float> scales_b{0.03f, 0.005f, 0.02f};
  RunDistinctParamsTest("SharedConstantDQ_PerAxisConvWeight", BuildF32SharedConvWeight(scales_a, scales_b),
                        BuildQdqSharedConvWeight(scales_a, scales_b), 13, "Conv2d");
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)

namespace {

constexpr int64_t kLpbqBlockSize = 16;
constexpr int64_t kLpbqBlocks = 4;
constexpr int64_t kLpbqInChannels = kLpbqBlockSize * kLpbqBlocks;
constexpr int64_t kLpbqOutChannels = 16;

std::vector<float> LpbqInput() {
  std::vector<float> data(kLpbqInChannels);
  for (size_t i = 0; i < data.size(); ++i) data[i] = -0.5f + static_cast<float>(i % 16) / 16.0f;
  return data;
}

int8_t LpbqWeightCode(size_t index) {
  return static_cast<int8_t>(static_cast<int>((index * 5) % 16) - 8);
}

// Integer block scales, limited to the 1..16 range the fusion accepts.
std::vector<uint8_t> LpbqIntScales() {
  std::vector<uint8_t> scales(kLpbqBlocks * kLpbqOutChannels);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(1 + i % 16);
  return scales;
}

std::vector<float> LpbqFloatScales(float multiplier) {
  std::vector<float> scales(kLpbqOutChannels);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = multiplier * (0.001f + 0.0001f * static_cast<float>(i));
  return scales;
}

GetTestModelFn BuildF32SharedLpbqWeight() {
  return [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("x", {1, kLpbqInChannels}, LpbqInput());
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");

    const std::vector<uint8_t> int_scales = LpbqIntScales();
    for (const auto& [tag, multiplier] : {std::pair<std::string, float>{"a", 1.0f}, {"b", 2.0f}}) {
      const std::vector<float> float_scales = LpbqFloatScales(multiplier);
      std::vector<float> weight(kLpbqInChannels * kLpbqOutChannels);
      for (size_t i = 0; i < weight.size(); ++i) {
        const size_t block = (i / kLpbqOutChannels) / kLpbqBlockSize;
        const size_t channel = i % kLpbqOutChannels;
        weight[i] = static_cast<float>(LpbqWeightCode(i)) *
                    static_cast<float>(int_scales[block * kLpbqOutChannels + channel]) * float_scales[channel];
      }
      builder.MakeInitializer<float>("w_" + tag, {kLpbqInChannels, kLpbqOutChannels}, weight);
      builder.AddNode("matmul_" + tag, "MatMul", {"x", "w_" + tag}, {"y_" + tag});
    }
  };
}

// Only "w_quantized" is shared; each branch has its own scale and zero-point initializers.
GetTestQDQModelFn<uint8_t> BuildQdqSharedLpbqWeight() {
  return [](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& /*output_qparams*/) {
    builder.MakeInput<float>("x", {1, kLpbqInChannels}, LpbqInput());
    builder.MakeOutput("y_a");
    builder.MakeOutput("y_b");

    std::vector<Int4x2> weight(Int4x2::CalcNumInt4Pairs(kLpbqInChannels * kLpbqOutChannels));
    for (size_t i = 0; i < weight.size() * 2; ++i) weight[i / 2].SetElem(i % 2, LpbqWeightCode(i));
    builder.MakeInitializer<Int4x2>("w_quantized", {kLpbqInChannels, kLpbqOutChannels}, weight);

    std::vector<Int4x2> weight_zp(Int4x2::CalcNumInt4Pairs(kLpbqBlocks * kLpbqOutChannels));
    for (size_t i = 0; i < weight_zp.size() * 2; ++i) weight_zp[i / 2].SetElem(i % 2, 0);

    constexpr float kActScale = 0.00005509183756657876f;
    constexpr uint16_t kActZp = 23715;
    constexpr float kOutScale = 0.0002f;
    constexpr uint16_t kOutZp = 32768;
    builder.AddQuantizeLinearNode<uint16_t>("act_q", "x", kActScale, kActZp, "x_q");

    for (const auto& [tag, multiplier] : {std::pair<std::string, float>{"a", 1.0f}, {"b", 2.0f}}) {
      builder.AddDequantizeLinearNode<uint16_t>("act_dq_" + tag, "x_q", kActScale, kActZp, "x_dq_" + tag);

      builder.MakeInitializer<uint8_t>("int_scales_" + tag, {kLpbqBlocks, kLpbqOutChannels}, LpbqIntScales());
      builder.AddDequantizeLinearNode<uint8_t>("scale_dq_" + tag, "int_scales_" + tag, LpbqFloatScales(multiplier),
                                               std::vector<uint8_t>(kLpbqOutChannels, 0), "w_scale_" + tag,
                                               {builder.MakeScalarAttribute("axis", static_cast<int64_t>(1))});

      builder.MakeInitializer<Int4x2>("w_zp_" + tag, {kLpbqBlocks, kLpbqOutChannels}, weight_zp);
      builder.AddNode("w_dq_" + tag, "DequantizeLinear", {"w_quantized", "w_scale_" + tag, "w_zp_" + tag},
                      {"w_dq_out_" + tag}, "",
                      {builder.MakeScalarAttribute("axis", static_cast<int64_t>(0)),
                       builder.MakeScalarAttribute("block_size", kLpbqBlockSize)});

      builder.AddNode("matmul_" + tag, "MatMul", {"x_dq_" + tag, "w_dq_out_" + tag}, {"matmul_out_" + tag});
      builder.AddQuantizeLinearNode<uint16_t>("out_q_" + tag, "matmul_out_" + tag, kOutScale, kOutZp,
                                              "y_q_" + tag);
      builder.AddDequantizeLinearNode<uint16_t>("out_dq_" + tag, "y_q_" + tag, kOutScale, kOutZp, "y_" + tag);
    }
  };
}

}  // namespace

// Test one LPBQ MatMul weight used with two sets of block scales (LPBQ fusion path).
TEST_F(QnnHTPBackendTests, SharedConstantDQ_LPBQMatMulWeight) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunDistinctParamsTest("SharedConstantDQ_LPBQMatMulWeight", BuildF32SharedLpbqWeight(), BuildQdqSharedLpbqWeight(),
                        21, "MatMul");
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)

namespace {

// Larger than the 1 MiB constant-folding limit as float, so the EP emits a runtime Dequantize per DQ node.
const std::vector<int64_t> kIfShape{1, 512, 520};
const std::vector<int64_t> kIfOutputShape{2, 512, 520};

std::vector<float> IfInput() {
  std::vector<float> data(512 * 520);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i % 16) / 16.0f;
  return data;
}

// Branch output is Concat(x * c_a, x * c_b); in the QDQ form c_a and c_b are two DQs of one initializer.
GraphProto MakeSharedConstantBranch(const std::string& prefix, float value_a, float value_b, bool qdq) {
  ModelTestBuilder branch;
  GraphProto graph;
  graph.set_name(prefix + "_branch");
  branch.graph_ = &graph;

  branch.MakeOutput<float>(prefix + "_out", kIfOutputShape);
  const size_t num_elements = 512 * 520;
  if (qdq) {
    branch.MakeInitializer<uint8_t>(prefix + "_c", kIfShape, std::vector<uint8_t>(num_elements, 255));
  }

  for (const auto& [tag, value] : {std::pair<std::string, float>{"a", value_a}, {"b", value_b}}) {
    const std::string name = prefix + "_" + tag;
    if (qdq) {
      branch.AddDequantizeLinearNode<uint8_t>(name + "_dq", prefix + "_c", value / 255.0f, 0, name + "_value");
    } else {
      branch.MakeInitializer<float>(name + "_value", kIfShape, std::vector<float>(num_elements, value));
    }
    branch.AddNode(name + "_mul", "Mul", {"x", name + "_value"}, {name + "_product"});
  }

  branch.AddNode(prefix + "_concat", "Concat", {prefix + "_a_product", prefix + "_b_product"}, {prefix + "_out"}, "",
                 {branch.MakeScalarAttribute("axis", static_cast<int64_t>(0))});
  return graph;
}

GetTestModelFn BuildIfSharedConstant(bool cond, bool qdq) {
  return [cond, qdq](ModelTestBuilder& builder) {
    builder.MakeInput<float>("x", kIfShape, IfInput());
    builder.MakeInput<bool>("cond", {1}, std::vector<bool>{cond});
    builder.MakeOutput<float>("if_out", kIfOutputShape);

    AttributeProto then_attr;
    then_attr.set_name("then_branch");
    then_attr.set_type(AttributeProto::GRAPH);
    *then_attr.mutable_g() = MakeSharedConstantBranch("then", 0.25f, 0.5f, qdq);

    AttributeProto else_attr;
    else_attr.set_name("else_branch");
    else_attr.set_type(AttributeProto::GRAPH);
    *else_attr.mutable_g() = MakeSharedConstantBranch("else", 2.0f, 1.0f, qdq);

    builder.AddNode("if_node", "If", {"cond"}, {"if_out"}, "", {then_attr, else_attr});
  };
}

void RunIfSharedConstantTest(bool cond) {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "cpu";
  provider_options["offload_graph_io_quantization"] = "0";

  auto qdq_fn = [cond](ModelTestBuilder& builder, std::vector<QuantParams<uint8_t>>& /*output_qparams*/) {
    BuildIfSharedConstant(cond, /*qdq=*/true)(builder);
  };
  RunSharedConstantTest(BuildIfSharedConstant(cond, /*qdq=*/false), qdq_fn, provider_options, 19);
}

}  // namespace

// Test a constant dequantized with two scales inside the taken then-branch.
TEST_F(QnnCPUBackendTests, SharedConstantDQ_IfThenBranch) {
  RunIfSharedConstantTest(/*cond=*/true);
}

// Same for the else-branch.
TEST_F(QnnCPUBackendTests, SharedConstantDQ_IfElseBranch) {
  RunIfSharedConstantTest(/*cond=*/false);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
