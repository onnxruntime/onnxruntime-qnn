// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "HTP/QnnHtpDeviceConfigShared.h"
#include "QnnTypes.h"
#include "nlohmann/json.hpp"

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/gemm/gemm_specs.h"

namespace onnxruntime::test {

inline ProviderOptions MakeGemmProviderOptions() {
  return {{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
}

inline ProviderOptions MakeGemmProviderOptions(const GemmMixedPrecisionSpec&) {
  auto options = MakeGemmProviderOptions();
#ifdef __linux__
  options["htp_arch"] = "73";
#endif
  return options;
}

inline ProviderOptions MakeGemmProviderOptions(const GemmWeightOnlySpec&) {
  return MakeGemmProviderOptions(GemmMixedPrecisionSpec{});
}

inline ProviderOptions MakeGemmProviderOptions(const GemmBlockSpec& spec) {
  auto options = MakeGemmProviderOptions();
#if defined(__linux__) && !defined(__aarch64__)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  if (spec.optimize) options["enable_block_quant_weight_optimization"] = "1";
  return options;
}

inline ProviderOptions MakeGemmProviderOptions(const GemmNativeSpec&) {
  auto options = MakeGemmProviderOptions();
  options["use_native_matmul"] = "1";
  return options;
}

inline ProviderOptions MakeGemmMatMulAddProviderOptions(bool signed_weight) {
  auto options = MakeGemmProviderOptions();
#if defined(__linux__) && !defined(__aarch64__)
  if (signed_weight) options["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8550);
#else
  (void)signed_weight;
#endif
  return options;
}

inline bool IsGemmBlockArchGateRequired(const GemmBlockSpec& spec) {
  return !spec.optimize || spec.weight_bits != 4 || spec.unsigned_weight || spec.u8_output;
}

inline std::vector<TestInputDef<float>> MakeGemmInputs(const GemmSpec& spec) {
  std::vector<TestInputDef<float>> inputs;
  const std::vector<int64_t> a_shape = spec.trans_a ? std::vector<int64_t>{spec.k, spec.m}
                                                    : std::vector<int64_t>{spec.m, spec.k};
  const std::vector<int64_t> b_shape = spec.trans_b ? std::vector<int64_t>{spec.n, spec.k}
                                                    : std::vector<int64_t>{spec.k, spec.n};
  switch (spec.pattern) {
    case GemmInputPattern::RowBroadcast:
      inputs.emplace_back(a_shape, false, std::vector<float>{1, 2, 3, 4, -1, -2, -3, -4});
      inputs.emplace_back(b_shape, spec.static_b, std::vector<float>(12, 1.0f));
      if (spec.has_bias) inputs.emplace_back(std::vector<int64_t>{3}, spec.static_c, std::vector<float>{1, 2, 3});
      break;
    case GemmInputPattern::PerChannel:
      inputs.emplace_back(a_shape, false, GetFloatDataInRange(-1.0f, 1.0f, SizeOfShape(a_shape)));
      inputs.emplace_back(b_shape, spec.static_b, GetFloatDataInRange(-0.5f, 0.5f, SizeOfShape(b_shape)));
      if (spec.has_bias) inputs.emplace_back(std::vector<int64_t>{spec.n}, spec.static_c,
                                             GetFloatDataInRange(-0.5f, 0.5f, spec.n));
      break;
    case GemmInputPattern::Linear:
    case GemmInputPattern::Wide:
      inputs.emplace_back(a_shape, false, GetFloatDataInRange(-10.0f, 10.0f, SizeOfShape(a_shape)));
      inputs.emplace_back(b_shape, spec.static_b, GetFloatDataInRange(-5.0f, 5.0f, SizeOfShape(b_shape)));
      if (spec.has_bias) {
        const std::vector<int64_t> c_shape = spec.pattern == GemmInputPattern::Wide
                                                 ? std::vector<int64_t>{spec.n}
                                                 : std::vector<int64_t>{1, spec.n};
        inputs.emplace_back(c_shape, spec.static_c, GetFloatDataInRange(-1.0f, 1.0f, spec.n));
      }
      break;
  }
  return inputs;
}

inline std::vector<ONNX_NAMESPACE::AttributeProto> MakeGemmAttributes(const GemmSpec& spec) {
  std::vector<ONNX_NAMESPACE::AttributeProto> attrs;
  if (spec.trans_a) attrs.push_back(MakeAttribute("transA", int64_t{1}));
  if (spec.trans_b) attrs.push_back(MakeAttribute("transB", int64_t{1}));
  if (spec.beta_zero) attrs.push_back(MakeAttribute("beta", 0.0f));
  return attrs;
}

inline GetTestModelFn BuildGemmFp32Model(const GemmSpec& spec) {
  return BuildOpTestCase<float>("Gemm_node", "Gemm", MakeGemmInputs(spec), {}, MakeGemmAttributes(spec));
}

inline GemmSpec MakeGemmNativeShape(const GemmNativeSpec& spec) {
  return {4, 8, 3, true, true, spec.trans_a, spec.trans_b, spec.with_bias, false, GemmInputPattern::Wide};
}

inline GemmSpec MakeGemmMixedPrecisionShape(const GemmMixedPrecisionSpec& spec) {
  return {2, 16, 8, true, true, false, false, spec.with_bias, false, GemmInputPattern::PerChannel};
}

inline GemmSpec MakeGemmWeightOnlyShape(const GemmWeightOnlySpec& spec) {
  return {4, 16, 8, true, true, true, spec.trans_b, true, false, GemmInputPattern::PerChannel};
}

template <typename Out>
QuantParams<Out> MakeGemmOutputQuantParams(const GetTestModelFn& reference, int opset) {
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, reference, opset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(model->model_data, "gemm_snapshot_f32", model->builder.feeds_, outputs);
  if (outputs.size() != 1) {
    ADD_FAILURE() << "Expected one FP32 Gemm reference output";
    return {};
  }
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    ADD_FAILURE() << "Expected a FP32 Gemm reference output";
    return {};
  }
  return GetDataQuantParams<Out>(
      gsl::span<const float>(outputs[0].GetTensorData<float>(), info.GetElementCount()));
}

template <typename ActivationQType, typename WeightQType, typename OutputQType>
GetTestQDQModelFn<OutputQType> BuildGemmQDQMixedPrecisionModel(
    const std::vector<TestInputDef<float>>& input_defs,
    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs) {
  return [input_defs, attrs](ModelTestBuilder& builder,
                             std::vector<QuantParams<OutputQType>>& output_qparams) {
    const size_t num_inputs = input_defs.size();
    QNN_ASSERT(num_inputs == 2 || num_inputs == 3);

    MakeTestInput(builder, "A", input_defs[0]);
    const QuantParams<ActivationQType> a_qparams = GetTestInputQuantParams<ActivationQType>(input_defs[0]);
    const std::string a_qdq = AddQDQNodePair<ActivationQType>(builder, "qdq_a", "A", a_qparams.scale,
                                                              a_qparams.zero_point);

    // B is [K, N], so output-channel quantization uses axis 1.
    const auto weight_shape = input_defs[1].GetShape();
    std::vector<float> weight_scales;
    std::vector<WeightQType> weight_zero_points;
    GetTestInputQuantParamsPerChannel<WeightQType>(input_defs[1], weight_scales, weight_zero_points,
                                                   /*axis=*/1, /*symmetric=*/true);
    std::vector<WeightQType> quantized_weights(SizeOfShape(weight_shape));
    QuantizeValues<float, WeightQType>(input_defs[1].GetRawData(), quantized_weights, weight_shape,
                                       weight_scales, weight_zero_points, /*axis=*/1);
    builder.MakeInitializer<WeightQType>("B_q", weight_shape, quantized_weights);
    builder.AddDequantizeLinearNode<WeightQType>("B_dq", "B_q", weight_scales, weight_zero_points, "B",
                                                 {test::MakeAttribute("axis", static_cast<int64_t>(1))});

    std::vector<std::string> gemm_inputs{a_qdq, "B"};

    if (num_inputs == 3) {
      const auto bias_shape = input_defs[2].GetShape();
      const size_t num_channels = static_cast<size_t>(bias_shape.back());
      std::vector<float> bias_scales(num_channels);
      for (size_t c = 0; c < num_channels; ++c) {
        const float weight_scale = c < weight_scales.size() ? weight_scales[c] : weight_scales[0];
        bias_scales[c] = a_qparams.scale * weight_scale;
      }
      std::vector<int32_t> bias_zero_points(num_channels, 0);
      std::vector<int32_t> quantized_bias(SizeOfShape(bias_shape));
      QuantizeValues<float, int32_t>(input_defs[2].GetRawData(), quantized_bias, bias_shape, bias_scales,
                                     bias_zero_points, /*axis=*/0);
      builder.MakeInitializer<int32_t>("C_q", bias_shape, quantized_bias);
      builder.AddDequantizeLinearNode<int32_t>("C_dq", "C_q", bias_scales, bias_zero_points, "C",
                                               {test::MakeAttribute("axis", static_cast<int64_t>(0))});
      gemm_inputs.push_back("C");
    }

    builder.AddNode("gemm", "Gemm", gemm_inputs, {"Y"}, "", attrs);

    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(
        builder, "qdq_out", "Y", output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename WeightQType, typename OutputQType>
GetTestQDQModelFn<OutputQType> BuildGemmQDQWeightOnlyModel(
    const std::vector<TestInputDef<float>>& input_defs,
    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
    bool trans_b,
    bool with_weight_q) {
  return [input_defs, attrs, trans_b, with_weight_q](ModelTestBuilder& builder,
                                                     std::vector<QuantParams<OutputQType>>& output_qparams) {
    MakeTestInput(builder, "A", input_defs[0]);

    // Output channels are N: axis 1 of B [K, N] (transB=0), or axis 0 of B [N, K] (transB=1).
    const int64_t axis = trans_b ? 0 : 1;
    const auto weight_shape = input_defs[1].GetShape();
    std::vector<float> weight_scales;
    std::vector<WeightQType> weight_zero_points;
    GetTestInputQuantParamsPerChannel<WeightQType>(input_defs[1], weight_scales, weight_zero_points, axis,
                                                   /*symmetric=*/true);
    const std::vector<ONNX_NAMESPACE::AttributeProto> axis_attr{test::MakeAttribute("axis", axis)};

    if (with_weight_q) {
      builder.MakeInitializer<float>("B_fp32", weight_shape, input_defs[1].GetRawData());
      builder.AddQuantizeLinearNode<WeightQType>("B_q_node", "B_fp32", weight_scales, weight_zero_points, "B_q",
                                                 axis_attr);
    } else {
      std::vector<WeightQType> quantized_weights(SizeOfShape(weight_shape));
      QuantizeValues<float, WeightQType>(input_defs[1].GetRawData(), quantized_weights, weight_shape,
                                         weight_scales, weight_zero_points, axis);
      builder.MakeInitializer<WeightQType>("B_q", weight_shape, quantized_weights);
    }
    builder.AddDequantizeLinearNode<WeightQType>("B_dq", "B_q", weight_scales, weight_zero_points, "B",
                                                 axis_attr);

    MakeTestInput(builder, "C", input_defs[2]);
    builder.AddNode("gemm", "Gemm", {"A", "B", "C"}, {"Y"}, "", attrs);

    AddQDQNodePairWithOutputAsGraphOutput<OutputQType>(builder, "qdq_out", "Y", output_qparams[0].scale,
                                                       output_qparams[0].zero_point);
  };
}

inline GetTestModelFn BuildGemmMatMulAddModel(int64_t K, int64_t N) {
  return [K, N](ModelTestBuilder& builder) {
    constexpr int64_t batch = 1;
    const std::vector<int64_t> input_shape = {batch, K};
    const std::vector<int64_t> weight_shape = {K, N};

    // 4 dynamic inputs
    builder.MakeInput<float>("A1", input_shape, -1.0f, 1.0f);
    builder.MakeInput<float>("A2", input_shape, -1.0f, 1.0f);
    builder.MakeInput<float>("A3", input_shape, -1.0f, 1.0f);
    builder.MakeInput<float>("A4", input_shape, -1.0f, 1.0f);

    // Shared static weight
    builder.MakeInitializer<float>("W", weight_shape, -1.0f, 1.0f);

    // 4 MatMul nodes
    builder.AddNode("matmul_1", "MatMul", {"A1", "W"}, {"mm1"});
    builder.AddNode("matmul_2", "MatMul", {"A2", "W"}, {"mm2"});
    builder.AddNode("matmul_3", "MatMul", {"A3", "W"}, {"mm3"});
    builder.AddNode("matmul_4", "MatMul", {"A4", "W"}, {"mm4"});

    // Chain of Adds: add1 = mm1 + mm2, add2 = add1 + mm3, add3 = add2 + mm4
    builder.AddNode("add_1", "Add", {"mm1", "mm2"}, {"add1"});
    builder.AddNode("add_2", "Add", {"add1", "mm3"}, {"add2"});
    builder.AddNode("add_3", "Add", {"add2", "mm4"}, {"add3"});

    builder.MakeOutput("add3");
  };
}

inline GetTestModelFn BuildGemmMatMulAddColumnBroadcastModel(int64_t M, int64_t K, int64_t N) {
  return [M, K, N](ModelTestBuilder& builder) {
    builder.MakeInput<float>("A", {M, K}, -1.0f, 1.0f);
    builder.MakeInput<float>("C_A", {M, K}, -1.0f, 1.0f);
    builder.MakeInitializer<float>("W", {K, N}, -1.0f, 1.0f);
    builder.MakeInitializer<float>("C_W", {K, 1}, -1.0f, 1.0f);

    builder.AddNode("column_matmul", "MatMul", {"C_A", "C_W"}, {"C"});
    builder.AddNode("matmul", "MatMul", {"A", "W"}, {"matmul_out"});
    builder.AddNode("add", "Add", {"matmul_out", "C"}, {"Y"});
    builder.MakeOutput("Y");
  };
}

inline GetTestModelFn BuildGemmQDQBlockModel(const GemmBlockSpec& spec) {
  const auto [M, K, N, block_size, trans_b, include_bias, weight_bits, weight_is_unsigned,
              trans_a, use_rank2_bias, use_per_channel_bias, use_uint8_output, optimize] = spec;
  (void)optimize;
  return [M, K, N, block_size, trans_b, include_bias, weight_bits,
          weight_is_unsigned, trans_a, use_rank2_bias, use_per_channel_bias,
          use_uint8_output](ModelTestBuilder& builder) -> void {
    const int64_t num_blocks = K / block_size;  // caller ensures K % block_size == 0

    // Activation A: float → Q(uint16) → DQ
    // transA=0: A=[M,K]; transA=1: A=[K,M].
    const std::vector<int64_t> act_shape = trans_a == 0 ? std::vector<int64_t>{M, K}
                                                        : std::vector<int64_t>{K, M};
    auto input_def = TestInputDef<float>(act_shape, false, -1.0f, 1.0f);
    MakeTestInput<float>(builder, "input", input_def);
    const float act_scale = 2.0f / 65534.0f;
    const uint16_t act_zp = 32767;
    const std::string act_dql_out = AddQDQNodePair<uint16_t>(builder, "act", "input", act_scale, act_zp);

    // Weight B initializer + DQ(block_size)
    // transB=0: B=[K,N], scale=[K/bs, N], axis=0.
    // transB=1: B=[N,K], scale=[N, K/bs], axis=1.
    const std::vector<int64_t> weight_shape = trans_b == 0 ? std::vector<int64_t>{K, N}
                                                           : std::vector<int64_t>{N, K};
    const std::vector<int64_t> scale_shape = trans_b == 0 ? std::vector<int64_t>{num_blocks, N}
                                                          : std::vector<int64_t>{N, num_blocks};
    const int64_t block_axis = trans_b == 0 ? 0 : 1;
    builder.MakeInitializer<float>("weight_scale", scale_shape, 0.01f, 0.05f);

    const size_t num_elems = static_cast<size_t>(K * N);
    if (weight_bits == 4 && !weight_is_unsigned) {
      std::vector<Int4x2> wd(Int4x2::CalcNumInt4Pairs(num_elems));
      for (size_t i = 0; i < num_elems; ++i) wd[i >> 1].SetElem(i & 1, static_cast<int8_t>((i % 7) - 3));
      builder.MakeInitializer<Int4x2>("weight_quant", weight_shape, wd);
    } else if (weight_bits == 4 && weight_is_unsigned) {
      std::vector<UInt4x2> wd(UInt4x2::CalcNumInt4Pairs(num_elems));
      for (size_t i = 0; i < num_elems; ++i) wd[i >> 1].SetElem(i & 1, static_cast<uint8_t>(i % 15));
      builder.MakeInitializer<UInt4x2>("weight_quant", weight_shape, wd);
    } else if (weight_is_unsigned) {
      std::vector<uint8_t> wd(num_elems);
      for (size_t i = 0; i < num_elems; ++i) wd[i] = static_cast<uint8_t>(i % 127);
      builder.MakeInitializer<uint8_t>("weight_quant", weight_shape, wd);
    } else {
      std::vector<int8_t> wd(num_elems);
      for (size_t i = 0; i < num_elems; ++i) wd[i] = static_cast<int8_t>((i % 127) - 63);
      builder.MakeInitializer<int8_t>("weight_quant", weight_shape, wd);
    }
    builder.AddNode("weight_dql", "DequantizeLinear",
                    {"weight_quant", "weight_scale"}, {"weight_dql_out"}, "",
                    {builder.MakeScalarAttribute("axis", block_axis),
                     builder.MakeScalarAttribute("block_size", block_size)});

    // Gemm
    std::vector<std::string> gemm_inputs = {act_dql_out, "weight_dql_out"};
    std::vector<ONNX_NAMESPACE::AttributeProto> gemm_attrs;
    gemm_attrs.push_back(builder.MakeScalarAttribute("transB", static_cast<int64_t>(trans_b)));
    if (trans_a != 0) {
      gemm_attrs.push_back(builder.MakeScalarAttribute("transA", static_cast<int64_t>(trans_a)));
    }
    if (include_bias) {
      // INT32-quantized bias. Matches Conv BQ bias pattern.
      const float bias_scale = act_scale * 0.03f;
      const std::vector<int64_t> bias_shape = use_rank2_bias ? std::vector<int64_t>{1, N}
                                                             : std::vector<int64_t>{N};
      std::vector<ONNX_NAMESPACE::AttributeProto> bias_dq_attrs;
      if (use_per_channel_bias) {
        std::vector<float> bias_scales(static_cast<size_t>(N));
        std::vector<int32_t> bias_zero_points(static_cast<size_t>(N), 0);
        for (size_t i = 0; i < bias_scales.size(); ++i) {
          bias_scales[i] = bias_scale * static_cast<float>(i + 1);
        }
        builder.MakeInitializer<float>("bias_scale", {N}, bias_scales);
        builder.MakeInitializer<int32_t>("bias_zp", {N}, bias_zero_points);
        bias_dq_attrs.push_back(builder.MakeScalarAttribute("axis", static_cast<int64_t>(1)));
      } else {
        builder.MakeScalarInitializer<float>("bias_scale", bias_scale);
        builder.MakeScalarInitializer<int32_t>("bias_zp", 0);
      }
      std::vector<int32_t> bias_values(SizeOfShape(bias_shape));
      for (size_t i = 0; i < bias_values.size(); ++i) {
        const int32_t magnitude = static_cast<int32_t>((i + 1) * 1000);
        bias_values[i] = i % 2 == 0 ? magnitude : -magnitude;
      }
      builder.MakeInitializer<int32_t>("bias_quant", bias_shape, bias_values);
      builder.AddNode("bias_dql", "DequantizeLinear",
                      {"bias_quant", "bias_scale", "bias_zp"}, {"bias_dql_out"}, "", bias_dq_attrs);
      gemm_inputs.push_back("bias_dql_out");
    }
    builder.AddNode("gemm", "Gemm", gemm_inputs, {"gemm_out"}, kOnnxDomain, gemm_attrs);

    // Output: Gemm → Q(uint16) → DQ → graph output
    if (use_uint8_output) {
      const float out_scale = 4.0f / 254.0f;
      const uint8_t out_zp = 127;
      AddQDQNodePairWithOutputAsGraphOutput<uint8_t>(builder, "out", "gemm_out", out_scale, out_zp);
    } else {
      const float out_scale = 4.0f / 65534.0f;
      const uint16_t out_zp = 32767;
      AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "out", "gemm_out", out_scale, out_zp);
    }
  };
}

template <typename ActQType, typename WtQType>
inline GetTestModelFn BuildGemmQDQMatMulAddModel(int64_t M, int64_t K, int64_t N, bool include_relu) {
  return [M, K, N, include_relu](ModelTestBuilder& builder) {
    const std::vector<int64_t> act_shape{1, M, K};
    const std::vector<int64_t> weight_shape{K, N};
    const std::vector<int64_t> bias_shape{N};

    MakeTestInput<float>(builder, "input", TestInputDef<float>(act_shape, false, -1.0f, 1.0f));
    QuantParams<ActQType> act_qp = QuantParams<ActQType>::Compute(-1.0f, 1.0f, /*symmetric=*/false);
    const std::string act_qdq = AddQDQNodePair<ActQType>(builder, "act", "input", act_qp.scale,
                                                         act_qp.zero_point, /*use_contrib_qdq=*/true);

    // Static weight -> DQ.
    QuantParams<WtQType> wt_qp = QuantParams<WtQType>::Compute(-0.5f, 0.5f, /*symmetric=*/true);
    TestInputDef<float> wt_def(weight_shape, /*is_initializer=*/true,
                               GetFloatDataInRange(-0.5f, 0.5f, static_cast<size_t>(K * N)));
    std::vector<WtQType> wt_quantized(static_cast<size_t>(K * N));
    const std::vector<float> wt_scales{wt_qp.scale};
    const std::vector<WtQType> wt_zps{wt_qp.zero_point};
    QuantizeValues<float, WtQType>(wt_def.GetRawData(), wt_quantized, weight_shape,
                                   wt_scales, wt_zps, std::nullopt);
    builder.MakeInitializer<WtQType>("weight_q", weight_shape, wt_quantized);
    builder.AddDequantizeLinearNode<WtQType>("weight_dq", "weight_q", wt_qp.scale,
                                             wt_qp.zero_point, "weight_dq", /*use_contrib_qdq=*/true);

    // MatMul.
    builder.AddNode("MatMul", "MatMul", {act_qdq, "weight_dq"}, {"mm_out"}, kOnnxDomain);

    // DQ'd int32 bias with bias_scale = act_scale * weight_scale.
    TestInputDef<float> bias_def(bias_shape, /*is_initializer=*/true,
                                 GetFloatDataInRange(-0.2f, 0.2f, static_cast<size_t>(N)));
    const std::string bias_dq = MakeTestQDQBiasInput(builder, "bias", bias_def,
                                                     act_qp.scale * wt_qp.scale, /*use_contrib_qdq=*/true);
    builder.AddNode("Add", "Add", {"mm_out", bias_dq}, {"add_out"}, kOnnxDomain);

    // Optional Relu.
    const std::string post_activation = include_relu ? "relu_out" : "add_out";
    if (include_relu) {
      builder.AddNode("Relu", "Relu", {"add_out"}, {"relu_out"});
    }

    // Output Q(zp=0) makes the encoding safe for the Relu fold; ORT normally drops
    // Relu itself in this case, but we assert that even if the Relu survives (e.g.,
    // because L2 cleanup decides to keep it), the group forms and QNN accepts the FC.
    QuantParams<ActQType> out_qp = QuantParams<ActQType>::Compute(0.0f, 8.0f, /*symmetric=*/false);
    AddQDQNodePairWithOutputAsGraphOutput<ActQType>(builder, "out", post_activation,
                                                    out_qp.scale, out_qp.zero_point,
                                                    /*use_contrib_qdq=*/true);
  };
}

inline GetTestModelFn BuildGemmQDQReshapeModel(const GemmReshapeSpec& cfg) {
  return [cfg](ModelTestBuilder& builder) {
    const std::vector<int64_t> act_shape = cfg.trans_a == 0
                                               ? std::vector<int64_t>{cfg.M, cfg.K}
                                               : std::vector<int64_t>{cfg.K, cfg.M};
    const std::vector<int64_t> weight_shape = cfg.trans_b == 0
                                                  ? std::vector<int64_t>{cfg.K, cfg.N}
                                                  : std::vector<int64_t>{cfg.N, cfg.K};

    MakeTestInput<float>(builder, "input", TestInputDef<float>(act_shape, false, -1.0f, 1.0f));
    QuantParams<uint16_t> act_qp = QuantParams<uint16_t>::Compute(-1.0f, 1.0f, /*symmetric=*/false);
    const std::string act_qdq = AddQDQNodePair<uint16_t>(builder, "act", "input", act_qp.scale,
                                                         act_qp.zero_point, /*use_contrib_qdq=*/true);

    QuantParams<uint8_t> wt_qp = QuantParams<uint8_t>::Compute(-0.5f, 0.5f, /*symmetric=*/true);
    TestInputDef<float> wt_def(weight_shape, /*is_initializer=*/true,
                               GetFloatDataInRange(-0.5f, 0.5f, static_cast<size_t>(cfg.K * cfg.N)));
    std::vector<uint8_t> wt_quantized(static_cast<size_t>(cfg.K * cfg.N));
    const std::vector<float> wt_scales{wt_qp.scale};
    const std::vector<uint8_t> wt_zps{wt_qp.zero_point};
    QuantizeValues<float, uint8_t>(wt_def.GetRawData(), wt_quantized, weight_shape,
                                   wt_scales, wt_zps, std::nullopt);
    builder.MakeInitializer<uint8_t>("weight_q", weight_shape, wt_quantized);
    builder.AddDequantizeLinearNode<uint8_t>("weight_dq", "weight_q", wt_qp.scale,
                                             wt_qp.zero_point, "weight_dq", /*use_contrib_qdq=*/true);

    std::vector<std::string> gemm_inputs{act_qdq, "weight_dq"};
    if (cfg.include_bias) {
      if (cfg.bias_from_intermediate) {
        // Build a NATIVE bias: MatMul produces the tensor consumed by Gemm as C. This is what
        // MatMulAddFusion normally rewrites into Gemm(C=intermediate), but here we assemble
        // the pattern by hand so the absorb-Reshape selector must reject it.
        std::vector<int64_t> mm_a_shape{cfg.M, cfg.K};
        std::vector<int64_t> mm_w_shape{cfg.K, cfg.N};
        builder.MakeInput<float>("bias_mm_a", mm_a_shape, -1.0f, 1.0f);
        builder.MakeInitializer<float>("bias_mm_w", mm_w_shape, -0.5f, 0.5f);
        const std::string bias_mm_dq_a = AddQDQNodePair<uint16_t>(builder, "bias_mm_a_qdq",
                                                                  "bias_mm_a", act_qp.scale,
                                                                  act_qp.zero_point, /*use_contrib_qdq=*/true);
        builder.AddNode("bias_mm", "MatMul", {bias_mm_dq_a, "bias_mm_w"}, {"bias_native"}, kOnnxDomain);
        gemm_inputs.push_back("bias_native");
      } else if (cfg.bias_is_overridable_initializer) {
        // Build an overridable initializer: the same tensor name appears as both a graph input and
        // an initializer. The runtime feed, not the initializer default, must determine the bias.
        const std::vector<int64_t> bias_shape = cfg.bias_shape.value_or(std::vector<int64_t>{cfg.N});
        const size_t num_bias_elems = SizeOfShape(bias_shape);
        const std::vector<int32_t> default_bias(num_bias_elems, 0);
        std::vector<int32_t> override_bias(num_bias_elems);
        for (size_t i = 0; i < num_bias_elems; ++i) {
          override_bias[i] = static_cast<int32_t>(1000 + i);
        }
        builder.MakeInitializer<int32_t>("bias", bias_shape, default_bias);
        builder.MakeInput<int32_t>("bias", bias_shape, override_bias);
        builder.AddDequantizeLinearNode<int32_t>("bias_dq", "bias", act_qp.scale * wt_qp.scale, 0,
                                                 "bias_dq_out", /*use_contrib_qdq=*/true);
        gemm_inputs.push_back("bias_dq_out");
      } else {
        const std::vector<int64_t> bias_shape = cfg.bias_shape.value_or(std::vector<int64_t>{cfg.N});
        TestInputDef<float> bias_def(bias_shape, cfg.bias_is_initializer,
                                     GetFloatDataInRange(-0.2f, 0.2f, SizeOfShape(bias_shape)));
        const std::string bias_dq = MakeTestQDQBiasInput(builder, "bias", bias_def,
                                                         act_qp.scale * wt_qp.scale, /*use_contrib_qdq=*/true);
        gemm_inputs.push_back(bias_dq);
      }
    }

    std::vector<ONNX_NAMESPACE::AttributeProto> gemm_attrs;
    gemm_attrs.push_back(test::MakeAttribute("transA", cfg.trans_a));
    gemm_attrs.push_back(test::MakeAttribute("transB", cfg.trans_b));
    builder.AddNode("gemm", "Gemm", gemm_inputs, {"gemm_out"}, kOnnxDomain, gemm_attrs);

    // Explicit Reshape rank-2 -> rank-3.
    const std::vector<int64_t> reshape_target{1, cfg.M, cfg.N};
    builder.Make1DInitializer<int64_t>("reshape_shape", reshape_target);
    builder.AddNode("reshape", "Reshape", {"gemm_out", "reshape_shape"}, {"reshape_out"});

    QuantParams<uint16_t> out_qp = QuantParams<uint16_t>::Compute(0.0f, 8.0f, /*symmetric=*/false);
    AddQDQNodePairWithOutputAsGraphOutput<uint16_t>(builder, "out", "reshape_out",
                                                    out_qp.scale, out_qp.zero_point,
                                                    /*use_contrib_qdq=*/true);
  };
}

using GemmGraph = nlohmann::json;

inline std::vector<const GemmGraph*> GetGemmGraphNodes(const GemmGraph& graph, std::string_view op) {
  std::vector<const GemmGraph*> result;
  for (const auto& node : graph.at("graph").at("nodes")) {
    if (node.at("type").get_ref<const std::string&>() == op) result.push_back(&node);
  }
  return result;
}

inline const GemmGraph& GetGemmGraphTensor(const GemmGraph& graph, const std::string& name) {
  return graph.at("graph").at("tensors").at(name);
}

inline std::string GetGemmGraphInput(const GemmGraph& node, size_t index = 0) {
  return node.at("input_names").at(index).get<std::string>();
}

inline std::string GetGemmGraphOutput(const GemmGraph& node) {
  return node.at("output_names").at(0).get<std::string>();
}

inline const GemmGraph* GetGemmGraphProducer(const GemmGraph& graph, const std::string& name,
                                             std::string_view op) {
  const auto candidates = GetGemmGraphNodes(graph, op);
  const auto it = std::find_if(candidates.begin(), candidates.end(),
                               [&](const auto* candidate) { return GetGemmGraphOutput(*candidate) == name; });
  return it == candidates.end() ? nullptr : *it;
}

inline const GemmGraph* GetGemmGraphConsumer(const GemmGraph& graph, const std::string& name,
                                             std::string_view op) {
  const auto candidates = GetGemmGraphNodes(graph, op);
  const auto it = std::find_if(candidates.begin(), candidates.end(),
                               [&](const auto* candidate) { return GetGemmGraphInput(*candidate) == name; });
  return it == candidates.end() ? nullptr : *it;
}

inline void AssertGemmTensor(const GemmGraph& graph, const std::string& name,
                             const std::vector<int64_t>& dims, Qnn_DataType_t dtype,
                             std::optional<Qnn_TensorType_t> storage = std::nullopt) {
  const auto& tensor = GetGemmGraphTensor(graph, name);
  EXPECT_EQ(tensor.at("dims").get<std::vector<int64_t>>(), dims) << name;
  EXPECT_EQ(tensor.at("data_type").get<uint32_t>(), static_cast<uint32_t>(dtype)) << name;
  if (storage) {
    EXPECT_EQ(tensor.at("type").get<uint32_t>(), static_cast<uint32_t>(*storage)) << name;
  }
}

inline void AssertGemmQuantization(const GemmGraph& graph, const std::string& name,
                                   float scale, int32_t offset) {
  const auto& quant = GetGemmGraphTensor(graph, name).at("quant_params");
  ASSERT_EQ(quant.at("encoding").get<uint32_t>(), static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_SCALE_OFFSET));
  const auto& params = quant.at("scale_offset");
  EXPECT_FLOAT_EQ(params.at("scale").get<float>(), scale) << name;
  EXPECT_EQ(params.at("offset").get<int32_t>(), offset) << name;
}

inline void AssertGemmTranspose(const GemmGraph& graph, const std::string& value,
                                const std::vector<int64_t>& input_shape, Qnn_DataType_t dtype) {
  const auto* transpose = GetGemmGraphProducer(graph, value, "Transpose");
  ASSERT_NE(transpose, nullptr) << value;
  const auto& perm = transpose->at("tensor_params").at("perm");
  ASSERT_EQ(perm.size(), 1u);
  EXPECT_EQ(perm.begin().value().at("data").get<std::vector<int64_t>>(), (std::vector<int64_t>{1, 0}));
  AssertGemmTensor(graph, GetGemmGraphInput(*transpose), input_shape, dtype);
}

inline void AssertGemmGraphOutput(const GemmGraph& graph, const std::string& quantized,
                                  const std::vector<int64_t>& shape) {
  const auto* dq = GetGemmGraphConsumer(graph, quantized, "Dequantize");
  ASSERT_NE(dq, nullptr);
  AssertGemmTensor(graph, GetGemmGraphOutput(*dq), shape, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_READ);
}

template <typename A, typename B>
void AssertGemmGraph(const GemmGraph& graph, const GemmQDQSpec& spec,
                     const QuantParams<A>& output, bool session) {
  const auto& shape = spec.shape;
  const auto inputs = MakeGemmInputs(shape);
  const auto a_params = GetTestInputQuantParams<A>(inputs[0]);
  const auto b_params = GetTestInputQuantParams<B>(inputs[1]);
  constexpr auto a_type = std::is_same_v<A, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  constexpr auto b_type = std::is_same_v<B, uint16_t> ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8;
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  ASSERT_EQ(fc.size(), 1u);
  EXPECT_TRUE(GetGemmGraphNodes(graph, "MatMul").empty());
  EXPECT_TRUE(GetGemmGraphNodes(graph, "ElementWiseAdd").empty());
  const bool bias = shape.has_bias && !shape.beta_zero;
  ASSERT_EQ(fc[0]->at("input_names").size(), bias ? 3u : 2u);
  const auto a = GetGemmGraphInput(*fc[0]);
  const auto b = GetGemmGraphInput(*fc[0], 1);
  const auto y = GetGemmGraphOutput(*fc[0]);
  AssertGemmTensor(graph, a, {shape.m, shape.k}, a_type, (!session && !shape.trans_a) ? std::optional<Qnn_TensorType_t>{QNN_TENSOR_TYPE_APP_WRITE} : std::nullopt);
  AssertGemmTensor(graph, b, {shape.n, shape.k}, b_type, shape.static_b ? std::optional<Qnn_TensorType_t>{QNN_TENSOR_TYPE_STATIC} : std::nullopt);
  AssertGemmTensor(graph, y, {shape.m, shape.n}, a_type, session ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ);
  EXPECT_EQ(GetGemmGraphNodes(graph, "Transpose").size(),
            static_cast<size_t>(shape.trans_a) + static_cast<size_t>(!shape.static_b && !shape.trans_b));
  if (shape.trans_a) AssertGemmTranspose(graph, a, {shape.k, shape.m}, a_type);
  if (!shape.static_b && !shape.trans_b) AssertGemmTranspose(graph, b, {shape.k, shape.n}, b_type);
  AssertGemmQuantization(graph, a, a_params.scale, -static_cast<int32_t>(a_params.zero_point));
  AssertGemmQuantization(graph, b, b_params.scale, -static_cast<int32_t>(b_params.zero_point));
  AssertGemmQuantization(graph, y, output.scale, -static_cast<int32_t>(output.zero_point));
  if (bias) {
    const auto c = GetGemmGraphInput(*fc[0], 2);
    AssertGemmTensor(graph, c, {shape.n}, QNN_DATATYPE_SFIXED_POINT_32,
                     shape.static_c ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE);
    AssertGemmQuantization(graph, c, a_params.scale * b_params.scale, 0);
  }
  if (session) {
    const auto* a_transpose = shape.trans_a ? GetGemmGraphProducer(graph, a, "Transpose") : nullptr;
    if (shape.trans_a) {
      ASSERT_NE(a_transpose, nullptr);
    }
    const auto a_edge = a_transpose ? GetGemmGraphInput(*a_transpose) : a;
    const auto* a_q = GetGemmGraphProducer(graph, a_edge, "Quantize");
    ASSERT_NE(a_q, nullptr);
    AssertGemmTensor(graph, GetGemmGraphInput(*a_q), inputs[0].GetShape(), QNN_DATATYPE_FLOAT_32,
                     QNN_TENSOR_TYPE_APP_WRITE);
    if (!shape.static_b) {
      const auto* b_transpose = shape.trans_b ? nullptr : GetGemmGraphProducer(graph, b, "Transpose");
      if (!shape.trans_b) {
        ASSERT_NE(b_transpose, nullptr);
      }
      const auto b_edge = b_transpose ? GetGemmGraphInput(*b_transpose) : b;
      const auto* b_q = GetGemmGraphProducer(graph, b_edge, "Quantize");
      ASSERT_NE(b_q, nullptr);
      AssertGemmTensor(graph, GetGemmGraphInput(*b_q), inputs[1].GetShape(), QNN_DATATYPE_FLOAT_32,
                       QNN_TENSOR_TYPE_APP_WRITE);
    }
    AssertGemmGraphOutput(graph, y, {shape.m, shape.n});
  }
}

inline void AssertGemmNativeMatMulGraph(const GemmGraph& graph, const GemmNativeSpec& spec) {
  const auto mm = GetGemmGraphNodes(graph, "MatMul");
  ASSERT_EQ(mm.size(), 1u);
  EXPECT_TRUE(GetGemmGraphNodes(graph, "FullyConnected").empty());
  EXPECT_TRUE(GetGemmGraphNodes(graph, "Transpose").empty());
  ASSERT_EQ(mm[0]->at("input_names").size(), 2u);
  const auto& params = mm[0]->at("scalar_params");
  EXPECT_EQ(params.at("transpose_in0").begin().value().get<int>(), static_cast<int>(spec.trans_a));
  EXPECT_EQ(params.at("transpose_in1").begin().value().get<int>(), static_cast<int>(spec.trans_b));
  AssertGemmTensor(graph, GetGemmGraphInput(*mm[0]), spec.trans_a ? std::vector<int64_t>{8, 4} : std::vector<int64_t>{4, 8},
                   QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_WRITE);
  AssertGemmTensor(graph, GetGemmGraphInput(*mm[0], 1), spec.trans_b ? std::vector<int64_t>{3, 8} : std::vector<int64_t>{8, 3},
                   QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_STATIC);
  const auto out = GetGemmGraphOutput(*mm[0]);
  AssertGemmTensor(graph, out, {4, 3}, QNN_DATATYPE_FLOAT_32,
                   spec.with_bias ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ);
  const auto add = GetGemmGraphNodes(graph, "ElementWiseAdd");
  ASSERT_EQ(add.size(), spec.with_bias ? 1u : 0u);
  if (spec.with_bias) {
    ASSERT_EQ(add[0]->at("input_names").size(), 2u);
    EXPECT_EQ(GetGemmGraphInput(*add[0]), out);
    AssertGemmTensor(graph, GetGemmGraphInput(*add[0], 1), {3}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_STATIC);
    AssertGemmTensor(graph, GetGemmGraphOutput(*add[0]), {4, 3}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_READ);
  }
}

template <typename A, typename Out>
void AssertGemmMixedPrecisionGraph(const GemmGraph& graph, const GemmMixedPrecisionSpec& spec,
                                   const QuantParams<Out>& output) {
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  const auto cv = GetGemmGraphNodes(graph, "Convert");
  ASSERT_EQ(fc.size(), 1u);
  ASSERT_EQ(cv.size(), 1u);
  ASSERT_EQ(fc[0]->at("input_names").size(), spec.with_bias ? 3u : 2u);
  const auto activation = GetGemmGraphInput(*fc[0]);
  const auto weight = GetGemmGraphInput(*fc[0], 1);
  const auto fc_output = GetGemmGraphOutput(*fc[0]);
  const auto cv_in = GetGemmGraphInput(*cv[0]);
  const auto cv_out = GetGemmGraphOutput(*cv[0]);
  const auto inputs = MakeGemmInputs(MakeGemmMixedPrecisionShape(spec));
  const auto a = GetTestInputQuantParams<A>(inputs[0]);
  std::vector<float> weight_scales;
  std::vector<uint8_t> weight_zps;
  GetTestInputQuantParamsPerChannel<uint8_t>(inputs[1], weight_scales, weight_zps, 1, true);
  AssertGemmTensor(graph, weight, {8, 16}, QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_STATIC);
  const auto& wq = GetGemmGraphTensor(graph, weight).at("quant_params");
  ASSERT_EQ(wq.at("encoding").get<uint32_t>(), static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET));
  const auto& waxis = wq.at("axis_scale_offset");
  EXPECT_EQ(waxis.at("axis").get<int>(), 0);
  ASSERT_EQ(waxis.at("scale_offsets").size(), 8u);
  for (size_t i = 0; i < weight_scales.size(); ++i) {
    EXPECT_FLOAT_EQ(waxis.at("scale_offsets").at(i).at("scale").get<float>(), weight_scales[i]);
    EXPECT_EQ(waxis.at("scale_offsets").at(i).at("offset").get<int>(), -static_cast<int>(weight_zps[i]));
  }
  const GemmGraph* q = nullptr;
  if (spec.widen_activation) {
    EXPECT_EQ(cv_out, activation);
    AssertGemmTensor(graph, cv_in, {2, 16}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertGemmTensor(graph, cv_out, {2, 16}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmQuantization(graph, cv_in, a.scale, -static_cast<int32_t>(a.zero_point));
    AssertGemmQuantization(graph, cv_out, a.scale / 257.0f, -static_cast<int32_t>(a.zero_point) * 257);
    AssertGemmTensor(graph, fc_output, {2, 8}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmQuantization(graph, fc_output, output.scale, -static_cast<int32_t>(output.zero_point));
    q = GetGemmGraphProducer(graph, cv_in, "Quantize");
    AssertGemmGraphOutput(graph, fc_output, {2, 8});
  } else {
    EXPECT_EQ(cv_in, fc_output);
    AssertGemmTensor(graph, activation, {2, 16}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmQuantization(graph, activation, a.scale, -static_cast<int32_t>(a.zero_point));
    AssertGemmTensor(graph, cv_in, {2, 8}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmTensor(graph, cv_out, {2, 8}, QNN_DATATYPE_UFIXED_POINT_8);
    AssertGemmQuantization(graph, cv_in, output.scale / 257.0f, -static_cast<int32_t>(output.zero_point) * 257);
    AssertGemmQuantization(graph, cv_out, output.scale, -static_cast<int32_t>(output.zero_point));
    q = GetGemmGraphProducer(graph, activation, "Quantize");
    AssertGemmGraphOutput(graph, cv_out, {2, 8});
  }
  ASSERT_NE(q, nullptr);
  AssertGemmTensor(graph, GetGemmGraphInput(*q), {2, 16}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_WRITE);
  size_t application_inputs = 0;
  for (const auto& tensor : graph.at("graph").at("tensors")) {
    application_inputs += tensor.at("type").get<uint32_t>() == QNN_TENSOR_TYPE_APP_WRITE;
  }
  EXPECT_EQ(application_inputs, 1u);
  if (spec.with_bias) {
    const auto c = GetGemmGraphInput(*fc[0], 2);
    AssertGemmTensor(graph, c, {8}, QNN_DATATYPE_SFIXED_POINT_32, QNN_TENSOR_TYPE_STATIC);
    const auto& encoding = GetGemmGraphTensor(graph, c).at("quant_params").at("axis_scale_offset");
    EXPECT_EQ(encoding.at("axis").get<int>(), 0);
    const auto& ch = encoding.at("scale_offsets");
    ASSERT_EQ(ch.size(), 8u);
    const auto a_scale = spec.widen_activation ? a.scale / 257.0f : a.scale;
    for (size_t i = 0; i < weight_scales.size(); ++i) {
      EXPECT_FLOAT_EQ(ch.at(i).at("scale").get<float>(), a_scale * weight_scales[i]);
      EXPECT_EQ(ch.at(i).at("offset").get<int>(), 0);
    }
  }
}

inline void AssertGemmResidualGraph(const GemmGraph& graph, bool reshape, float scale, int32_t offset) {
  EXPECT_TRUE(GetGemmGraphNodes(graph, "FullyConnected").empty());
  const auto op = GetGemmGraphNodes(graph, reshape ? "Reshape" : "Quantize");
  ASSERT_EQ(op.size(), 1u);
  const auto input = GetGemmGraphInput(*op[0]);
  const auto output = GetGemmGraphOutput(*op[0]);
  size_t application_inputs = 0;
  for (const auto& tensor : graph.at("graph").at("tensors")) {
    application_inputs += tensor.at("type").get<uint32_t>() == QNN_TENSOR_TYPE_APP_WRITE;
  }
  EXPECT_EQ(application_inputs, 1u);
  if (reshape) {
    EXPECT_EQ(input, "gemm_out_q_to_dq");
    AssertGemmTensor(graph, input, {4, 6}, QNN_DATATYPE_UFIXED_POINT_16, QNN_TENSOR_TYPE_APP_WRITE);
    AssertGemmQuantization(graph, input, scale, offset);
    AssertGemmTensor(graph, output, {1, 4, 6}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmGraphOutput(graph, output, {1, 4, 6});
  } else {
    EXPECT_EQ(input, "Y");
    AssertGemmTensor(graph, input, {4, 8}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_WRITE);
    AssertGemmTensor(graph, output, {4, 8}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmGraphOutput(graph, output, {4, 8});
  }
  AssertGemmQuantization(graph, output, scale, offset);
}

inline void AssertGemmWeightOnlyGraph(const GemmGraph& graph, const GemmWeightOnlySpec& spec,
                                      const QuantParams<uint16_t>& output) {
  if (spec.alpha != 1.0f) {
    AssertGemmResidualGraph(graph, false, output.scale, -static_cast<int32_t>(output.zero_point));
    return;
  }
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  ASSERT_EQ(fc.size(), 1u);
  EXPECT_EQ(GetGemmGraphNodes(graph, "Cast").size(), 3u);
  EXPECT_EQ(GetGemmGraphNodes(graph, "Dequantize").size(), 1u);
  ASSERT_EQ(fc[0]->at("input_names").size(), 3u);
  const auto a_fc = GetGemmGraphInput(*fc[0]);
  const auto w = GetGemmGraphInput(*fc[0], 1);
  const auto c_fc = GetGemmGraphInput(*fc[0], 2);
  const auto out = GetGemmGraphOutput(*fc[0]);
  AssertGemmTensor(graph, a_fc, {4, 16}, QNN_DATATYPE_FLOAT_16);
  AssertGemmTensor(graph, w, {8, 16}, QNN_DATATYPE_SFIXED_POINT_8, QNN_TENSOR_TYPE_STATIC);
  AssertGemmTensor(graph, c_fc, {8}, QNN_DATATYPE_FLOAT_16);
  AssertGemmTensor(graph, out, {4, 8}, QNN_DATATYPE_FLOAT_16);
  const auto* a_cast = GetGemmGraphProducer(graph, a_fc, "Cast");
  const auto* c_cast = GetGemmGraphProducer(graph, c_fc, "Cast");
  const auto* y_cast = GetGemmGraphConsumer(graph, out, "Cast");
  ASSERT_NE(a_cast, nullptr);
  ASSERT_NE(c_cast, nullptr);
  ASSERT_NE(y_cast, nullptr);
  const auto a_trans = GetGemmGraphInput(*a_cast);
  AssertGemmTranspose(graph, a_trans, {16, 4}, QNN_DATATYPE_FLOAT_32);
  const auto* transpose = GetGemmGraphProducer(graph, a_trans, "Transpose");
  ASSERT_NE(transpose, nullptr);
  AssertGemmTensor(graph, GetGemmGraphInput(*transpose), {16, 4}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_WRITE);
  AssertGemmTensor(graph, GetGemmGraphInput(*c_cast), {8}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_STATIC);
  const auto y = GetGemmGraphOutput(*y_cast);
  AssertGemmTensor(graph, y, {4, 8}, QNN_DATATYPE_FLOAT_32);
  const auto* q = GetGemmGraphConsumer(graph, y, "Quantize");
  ASSERT_NE(q, nullptr);
  const auto quant = GetGemmGraphOutput(*q);
  AssertGemmQuantization(graph, quant, output.scale, -static_cast<int32_t>(output.zero_point));
  AssertGemmGraphOutput(graph, quant, {4, 8});
  const auto input_defs = MakeGemmInputs(MakeGemmWeightOnlyShape(spec));
  std::vector<float> scales;
  std::vector<int8_t> zps;
  GetTestInputQuantParamsPerChannel<int8_t>(input_defs[1], scales, zps, spec.trans_b ? 0 : 1, true);
  const auto& qmeta = GetGemmGraphTensor(graph, w).at("quant_params");
  ASSERT_EQ(qmeta.at("encoding").get<uint32_t>(), static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET));
  const auto& axis = qmeta.at("axis_scale_offset");
  EXPECT_EQ(axis.at("axis").get<int>(), 0);
  ASSERT_EQ(axis.at("scale_offsets").size(), scales.size());
  for (size_t i = 0; i < scales.size(); ++i) {
    EXPECT_FLOAT_EQ(axis.at("scale_offsets").at(i).at("scale").get<float>(), scales[i]);
    EXPECT_EQ(axis.at("scale_offsets").at(i).at("offset").get<int>(), -static_cast<int>(zps[i]));
  }
  size_t application_inputs = 0;
  for (const auto& tensor : graph.at("graph").at("tensors")) {
    application_inputs += tensor.at("type").get<uint32_t>() == QNN_TENSOR_TYPE_APP_WRITE;
  }
  EXPECT_EQ(application_inputs, 1u);
}

inline void AssertGemmBlockGraph(const GemmGraph& graph, const GemmBlockSpec& spec, bool session) {
  const bool lpbq = spec.optimize && spec.weight_bits == 4 && !spec.unsigned_weight;
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  const auto conv = GetGemmGraphNodes(graph, "Conv2d");
  ASSERT_EQ(fc.size(), lpbq ? 0u : 1u);
  ASSERT_EQ(conv.size(), lpbq ? 1u : 0u);
  const auto& op = lpbq ? *conv[0] : *fc[0];
  ASSERT_EQ(op.at("input_names").size(), spec.with_bias ? 3u : 2u);
  const auto a = GetGemmGraphInput(op);
  const auto b = GetGemmGraphInput(op, 1);
  const auto y = GetGemmGraphOutput(op);
  constexpr float a_scale = 2.0f / 65534.0f;
  constexpr float y_scale = 4.0f / 65534.0f;
  const std::vector<int64_t> a_onnx = spec.trans_a ? std::vector<int64_t>{spec.k, spec.m}
                                                   : std::vector<int64_t>{spec.m, spec.k};
  std::string input_u16;
  std::string output_u16;
  if (lpbq) {
    AssertGemmTensor(graph, b, {1, 1, spec.k, spec.n}, QNN_DATATYPE_SFIXED_POINT_8, QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(GetGemmGraphTensor(graph, b).at("quant_params").at("encoding").get<uint32_t>(),
              static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION));
    AssertGemmTensor(graph, a, {1, 1, spec.m, spec.k}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmQuantization(graph, a, a_scale, -32767);
    AssertGemmTensor(graph, y, {1, 1, spec.m, spec.n}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmQuantization(graph, y, y_scale, -32767);
    const auto* in_reshape = GetGemmGraphProducer(graph, a, "Reshape");
    const auto* out_reshape = GetGemmGraphConsumer(graph, y, "Reshape");
    ASSERT_NE(in_reshape, nullptr);
    ASSERT_NE(out_reshape, nullptr);
    EXPECT_EQ(GetGemmGraphNodes(graph, "Reshape").size(), 2u);
    input_u16 = GetGemmGraphInput(*in_reshape);
    AssertGemmTensor(graph, input_u16, {spec.m, spec.k}, QNN_DATATYPE_UFIXED_POINT_16);
    AssertGemmQuantization(graph, input_u16, a_scale, -32767);
    if (spec.trans_a) {
      AssertGemmTranspose(graph, input_u16, a_onnx, QNN_DATATYPE_UFIXED_POINT_16);
      const auto* transpose = GetGemmGraphProducer(graph, input_u16, "Transpose");
      ASSERT_NE(transpose, nullptr);
      input_u16 = GetGemmGraphInput(*transpose);
    }
    output_u16 = GetGemmGraphOutput(*out_reshape);
    if (spec.with_bias) {
      const auto c = GetGemmGraphInput(op, 2);
      AssertGemmTensor(graph, c, {spec.n}, QNN_DATATYPE_SFIXED_POINT_32, QNN_TENSOR_TYPE_STATIC);
      const auto& quant = GetGemmGraphTensor(graph, c).at("quant_params");
      // LPBQ requantization preserves the bias scale granularity and normalizes rank-2 bias to axis 0.
      if (spec.per_channel_bias) {
        ASSERT_EQ(quant.at("encoding").get<uint32_t>(),
                  static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET));
        const auto& encoding = quant.at("axis_scale_offset");
        EXPECT_EQ(encoding.at("axis").get<int>(), 0);
        const auto& scales = encoding.at("scale_offsets");
        ASSERT_EQ(scales.size(), static_cast<size_t>(spec.n));
        for (const auto& s : scales) {
          EXPECT_GT(s.at("scale").get<float>(), 0.0f);
          EXPECT_EQ(s.at("offset").get<int>(), 0);
        }
      } else {
        ASSERT_EQ(quant.at("encoding").get<uint32_t>(),
                  static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_SCALE_OFFSET));
        const auto& params = quant.at("scale_offset");
        EXPECT_GT(params.at("scale").get<float>(), 0.0f);
        EXPECT_EQ(params.at("offset").get<int>(), 0);
      }
    }
  } else {
    AssertGemmTensor(graph, b, {spec.n, spec.k}, QNN_DATATYPE_SFIXED_POINT_8, QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(GetGemmGraphTensor(graph, b).at("quant_params").at("encoding").get<uint32_t>(),
              static_cast<uint32_t>(QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK));
    AssertGemmTensor(graph, a, {spec.m, spec.k}, QNN_DATATYPE_FLOAT_16);
    AssertGemmTensor(graph, y, {spec.m, spec.n}, QNN_DATATYPE_FLOAT_16, QNN_TENSOR_TYPE_NATIVE);
    std::string a_fp16 = a;
    if (spec.trans_a) {
      AssertGemmTranspose(graph, a, a_onnx, QNN_DATATYPE_FLOAT_16);
      const auto* transpose = GetGemmGraphProducer(graph, a, "Transpose");
      ASSERT_NE(transpose, nullptr);
      a_fp16 = GetGemmGraphInput(*transpose);
    }
    const auto* dq = GetGemmGraphProducer(graph, a_fp16, "Dequantize");
    const auto* q = GetGemmGraphConsumer(graph, y, "Quantize");
    ASSERT_NE(dq, nullptr);
    ASSERT_NE(q, nullptr);
    input_u16 = GetGemmGraphInput(*dq);
    output_u16 = GetGemmGraphOutput(*q);
    if (spec.with_bias) {
      AssertGemmTensor(graph, GetGemmGraphInput(op, 2), {spec.n}, QNN_DATATYPE_FLOAT_16, QNN_TENSOR_TYPE_STATIC);
    }
  }
  EXPECT_EQ(GetGemmGraphNodes(graph, "Transpose").size(), spec.trans_a ? 1u : 0u);
  AssertGemmTensor(graph, input_u16, a_onnx, QNN_DATATYPE_UFIXED_POINT_16);
  AssertGemmQuantization(graph, input_u16, a_scale, -32767);
  AssertGemmTensor(graph, output_u16, {spec.m, spec.n}, QNN_DATATYPE_UFIXED_POINT_16,
                   session ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ);
  AssertGemmQuantization(graph, output_u16, y_scale, -32767);
  if (session) {
    const auto* q = GetGemmGraphProducer(graph, input_u16, "Quantize");
    ASSERT_NE(q, nullptr);
    AssertGemmTensor(graph, GetGemmGraphInput(*q), a_onnx, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_WRITE);
    AssertGemmGraphOutput(graph, output_u16, {spec.m, spec.n});
  }
}

inline void AssertGemmMatMulAddGraph(const GemmGraph& graph, bool column_bias) {
  const auto fcs = GetGemmGraphNodes(graph, "FullyConnected");
  const auto adds = GetGemmGraphNodes(graph, "ElementWiseAdd");
  ASSERT_EQ(fcs.size(), column_bias ? 2u : 4u);
  ASSERT_EQ(adds.size(), column_bias ? 1u : 3u);
  for (const auto* fc : fcs) ASSERT_EQ(fc->at("input_names").size(), 2u);
  if (column_bias) {
    EXPECT_EQ(GetGemmGraphOutput(*adds[0]), "Y");
    const auto* projected_c = GetGemmGraphProducer(graph, GetGemmGraphInput(*adds[0], 1), "FullyConnected");
    const auto* main_fc = GetGemmGraphProducer(graph, GetGemmGraphInput(*adds[0]), "FullyConnected");
    ASSERT_NE(projected_c, nullptr);
    ASSERT_NE(main_fc, nullptr);
    EXPECT_NE(projected_c, main_fc);
    EXPECT_EQ(GetGemmGraphInput(*projected_c), "C_A");
    EXPECT_EQ(GetGemmGraphInput(*main_fc), "A");
    AssertGemmTensor(graph, GetGemmGraphOutput(*projected_c), {2, 1}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_NATIVE);
    AssertGemmTensor(graph, GetGemmGraphOutput(*main_fc), {2, 3}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_NATIVE);
    AssertGemmTensor(graph, "Y", {2, 3}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_READ);
    return;
  }
  const auto* first = GetGemmGraphProducer(graph, "mm1", "FullyConnected");
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(GetGemmGraphInput(*first), "A1");
  for (int i = 1; i <= 3; ++i) {
    const auto* add = GetGemmGraphProducer(graph, "add" + std::to_string(i), "ElementWiseAdd");
    ASSERT_NE(add, nullptr);
    EXPECT_EQ(GetGemmGraphInput(*add, 1), i == 1 ? "mm1" : "add" + std::to_string(i - 1));
    const auto* fc = GetGemmGraphProducer(graph, GetGemmGraphInput(*add), "FullyConnected");
    ASSERT_NE(fc, nullptr);
    EXPECT_EQ(GetGemmGraphInput(*fc), "A" + std::to_string(i + 1));
    AssertGemmTensor(graph, GetGemmGraphInput(*fc, 1), {3, 4}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_STATIC);
    AssertGemmTensor(graph, GetGemmGraphOutput(*add), {1, 3}, QNN_DATATYPE_FLOAT_32,
                     i == 3 ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
  }
}

inline void AssertGemmQDQMatMulAddGraph(const GemmGraph& graph, bool signed_weight) {
  EXPECT_TRUE(GetGemmGraphNodes(graph, "Relu").empty());
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  ASSERT_EQ(fc.size(), 1u);
  ASSERT_EQ(fc[0]->at("input_names").size(), 3u);
  const auto a = GetGemmGraphInput(*fc[0]);
  const auto y = GetGemmGraphOutput(*fc[0]);
  AssertGemmTensor(graph, a, {8, 16}, QNN_DATATYPE_UFIXED_POINT_16);
  AssertGemmTensor(graph, GetGemmGraphInput(*fc[0], 1), {12, 16},
                   signed_weight ? QNN_DATATYPE_SFIXED_POINT_16 : QNN_DATATYPE_UFIXED_POINT_8, QNN_TENSOR_TYPE_STATIC);
  AssertGemmTensor(graph, GetGemmGraphInput(*fc[0], 2), {12}, QNN_DATATYPE_SFIXED_POINT_32, QNN_TENSOR_TYPE_STATIC);
  const auto* in_reshape = GetGemmGraphProducer(graph, a, "Reshape");
  const auto* out_reshape = GetGemmGraphConsumer(graph, y, "Reshape");
  ASSERT_NE(in_reshape, nullptr);
  ASSERT_NE(out_reshape, nullptr);
  const auto q_in = GetGemmGraphInput(*in_reshape);
  const auto* quant = GetGemmGraphProducer(graph, q_in, "Quantize");
  ASSERT_NE(quant, nullptr);
  AssertGemmTensor(graph, GetGemmGraphInput(*quant), {1, 8, 16}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_APP_WRITE);
  AssertGemmTensor(graph, q_in, {1, 8, 16}, QNN_DATATYPE_UFIXED_POINT_16);
  const auto out = GetGemmGraphOutput(*out_reshape);
  AssertGemmTensor(graph, y, {8, 12}, QNN_DATATYPE_UFIXED_POINT_16);
  AssertGemmTensor(graph, out, {1, 8, 12}, QNN_DATATYPE_UFIXED_POINT_16);
  const auto params = QuantParams<uint16_t>::Compute(0.0f, 8.0f);
  AssertGemmQuantization(graph, y, params.scale, 0);
  AssertGemmQuantization(graph, out, params.scale, 0);
  AssertGemmGraphOutput(graph, out, {1, 8, 12});
}

inline void AssertGemmQDQReshapeGraph(const GemmGraph& graph, const GemmReshapeSpec& spec) {
  const auto params = QuantParams<uint16_t>::Compute(0.0f, 8.0f);
  if (spec.bias_shape) {
    AssertGemmResidualGraph(graph, true, params.scale, 0);
    return;
  }
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  ASSERT_EQ(fc.size(), spec.bias_from_intermediate ? 2u : 1u);
  const auto reshapes = GetGemmGraphNodes(graph, "Reshape");
  ASSERT_EQ(reshapes.size(), 1u);
  const auto rank2 = GetGemmGraphInput(*reshapes[0]);
  const auto rank3 = GetGemmGraphOutput(*reshapes[0]);
  EXPECT_EQ(rank2, "gemm_out_q_to_dq");
  AssertGemmTensor(graph, rank2, {spec.M, spec.N}, QNN_DATATYPE_UFIXED_POINT_16);
  AssertGemmTensor(graph, rank3, {1, spec.M, spec.N}, QNN_DATATYPE_UFIXED_POINT_16);
  AssertGemmQuantization(graph, rank2, params.scale, 0);
  AssertGemmQuantization(graph, rank3, params.scale, 0);
  AssertGemmGraphOutput(graph, rank3, {1, spec.M, spec.N});
  const auto adds = GetGemmGraphNodes(graph, "ElementWiseAdd");
  if (spec.bias_from_intermediate) {
    ASSERT_EQ(adds.size(), 1u);
    const auto* q = GetGemmGraphProducer(graph, rank2, "Quantize");
    ASSERT_NE(q, nullptr);
    EXPECT_EQ(GetGemmGraphInput(*q), GetGemmGraphOutput(*adds[0]));
    const auto native_bias = GetGemmGraphInput(*adds[0], 1);
    const auto* bias_fc = GetGemmGraphProducer(graph, native_bias, "FullyConnected");
    const auto* main_fc = GetGemmGraphProducer(graph, GetGemmGraphInput(*adds[0]), "FullyConnected");
    ASSERT_NE(bias_fc, nullptr);
    ASSERT_NE(main_fc, nullptr);
    EXPECT_NE(bias_fc, main_fc);
    EXPECT_EQ(native_bias, "bias_native");
    EXPECT_EQ(main_fc->at("input_names").size(), 2u);
    AssertGemmTensor(graph, native_bias, {spec.M, spec.N}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_NATIVE);
    AssertGemmTensor(graph, GetGemmGraphOutput(*main_fc), {spec.M, spec.N}, QNN_DATATYPE_FLOAT_32, QNN_TENSOR_TYPE_NATIVE);
    return;
  }
  EXPECT_TRUE(adds.empty());
  EXPECT_EQ(GetGemmGraphOutput(*fc[0]), rank2);
  ASSERT_EQ(fc[0]->at("input_names").size(), 3u);
  const auto activation = GetGemmGraphInput(*fc[0]);
  if (spec.trans_a) AssertGemmTranspose(graph, activation, {spec.K, spec.M}, QNN_DATATYPE_UFIXED_POINT_16);
  EXPECT_EQ(GetGemmGraphNodes(graph, "Transpose").size(), spec.trans_a ? 1u : 0u);
  AssertGemmTensor(graph, activation, {spec.M, spec.K}, QNN_DATATYPE_UFIXED_POINT_16);
  AssertGemmTensor(graph, GetGemmGraphInput(*fc[0], 1), {spec.N, spec.K}, QNN_DATATYPE_UFIXED_POINT_8,
                   QNN_TENSOR_TYPE_STATIC);
  const auto bias = GetGemmGraphInput(*fc[0], 2);
  EXPECT_EQ(bias, "bias");
  AssertGemmTensor(graph, bias, {spec.N}, QNN_DATATYPE_SFIXED_POINT_32,
                   spec.bias_is_initializer && !spec.bias_is_overridable_initializer ? QNN_TENSOR_TYPE_STATIC
                                                                                     : QNN_TENSOR_TYPE_APP_WRITE);
  const auto a_params = QuantParams<uint16_t>::Compute(-1.0f, 1.0f);
  const auto w_params = QuantParams<uint8_t>::Compute(-0.5f, 0.5f, true);
  AssertGemmQuantization(graph, bias, a_params.scale * w_params.scale, 0);
}

}  // namespace onnxruntime::test
