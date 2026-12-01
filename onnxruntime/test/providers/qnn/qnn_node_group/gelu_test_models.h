// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

// Shared, unchanged legacy model generators. Keep input creation, constants,
// node order and QDQ helpers here so focused and legacy setup cannot drift.
#pragma once
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace gelu_test {

inline TestInputDef<float> MakeDirectGeluInput(bool u16, bool near_zero = false) {
  if (near_zero) {
    return {{1, 2, 3}, false, {-6.0f, -0.001f, 0.0f, 0.001f, 1.0f, 6.0f}};
  }
  if (u16) {
    return {{1, 2, 3}, false, {-10.0f, -8.4f, 0.0f, 4.3f, 7.1f, 10.0f}};
  }
  return {{1, 2, 3}, false, GetFloatDataInRange(-10.0f, 10.0f, 6)};
}

// Helper function to build GELU Pattern 1: root -> Mul -> Div/Mul -> Erf -> Add -> Mul
// Pattern 1:
//                   +-------Mul(0.5)---------------------+
//                   |                                    |
//                   |                                    v
//                [root] --> Div/Mul -----> Erf  --> Add --> Mul ==>
//                      (1.4142... or 1/1.4142...)   (1)

// Helper function to build GELU Pattern 2: Mul(0.5) after the main sequence
// Pattern 2:
//                   +------------------------------------+
//                   |                                    |
//                   |                                    v
//                [root] --> Div/Mul -----> Erf  --> Add --> Mul -->Mul ==>
//                          (1.4142... or 1/1.4142...)   (1)            (0.5)

// Helper function to build GELU Pattern 3 (ErfMul Pattern)
// Pattern 3:
//                   +-------------------------------------------+
//                   |                                           |
//                   |                                           v
//                [root] --> Div/Mul -----> Erf --> Mul --> Add --> Mul ==>
//                          (1.4142... or 1/1.4142...)  (0.5)   (0.5)

// Helper function to build GELU Pattern 4: 0.5 scale on the FIRST Mul after Add, ROOT on the FINAL Mul.
// Same node sequence as Pattern 2, but the roles of the two trailing Muls are swapped.
// Pattern 4:
//                   +--------------------------------------------+
//                   |                                            |
//                   |                                            v
//                [root] --> Div/Mul -----> Erf  --> Add --> Mul --> Mul ==>
//                          (1.4142... or 1/1.4142...)  (1)   (0.5)  (root)

// Helper function to build QDQ GELU Pattern 1
// QDQ is only at pattern boundaries (input and output), not around internal operators

// Helper function to build QDQ GELU Pattern 2
// QDQ is only at pattern boundaries (input and output), not around internal operators

// Helper function to build QDQ GELU Pattern 4 (0.5 on first Mul, root on final Mul)
// QDQ is only at pattern boundaries (input and output), not around internal operators

// Helper function to build QDQ GELU Pattern 3 (ErfMul Pattern)
// QDQ is only at pattern boundaries (input and output), not around internal operators

inline GetTestModelFn BuildGeluPattern1TestCase(const TestInputDef<float>& input_def, bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;  // 1 / sqrt(2)
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name(use_mul ? "gelu_pattern1_mul_graph" : "gelu_pattern1_graph");

    // input
    MakeTestInput<float>(builder, "input", input_def);

    // root -> Mul(0.5) -> mul_half_out
    builder.MakeScalarInitializer<float>("half", half);
    builder.AddNode("Mul_half",
                    "Mul",
                    {"input", "half"},
                    {"mul_half_out"},
                    kOnnxDomain);

    // root -> Div(sqrt2) or Mul(1/sqrt2) -> norm_out
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {"input", "inv_sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {"input", "sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    }

    // norm_out -> Erf -> erf_out
    builder.AddNode("Erf",
                    "Erf",
                    {"norm_out"},
                    {"erf_out"},
                    kOnnxDomain);

    // erf_out -> Add(1.0) -> add_out
    builder.MakeScalarInitializer<float>("one", one);
    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    // add_out * mul_half_out -> output
    builder.AddNode("Mul_out",
                    "Mul",
                    {"add_out", "mul_half_out"},
                    {"output"},
                    kOnnxDomain);

    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildGeluPattern2TestCase(const TestInputDef<float>& input_def, bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;  // 1 / sqrt(2)
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name(use_mul ? "gelu_pattern2_mul_graph" : "gelu_pattern2_graph");

    // input
    MakeTestInput<float>(builder, "input", input_def);

    // root -> Div(sqrt2) or Mul(1/sqrt2) -> norm_out
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {"input", "inv_sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {"input", "sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    }

    // norm_out -> Erf -> erf_out
    builder.AddNode("Erf",
                    "Erf",
                    {"norm_out"},
                    {"erf_out"},
                    kOnnxDomain);

    // erf_out -> Add(1.0) -> add_out
    builder.MakeScalarInitializer<float>("one", one);
    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    // root * add_out -> mul_out
    builder.AddNode("Mul_input",
                    "Mul",
                    {"input", "add_out"},
                    {"mul_out"},
                    kOnnxDomain);

    // mul_out * 0.5 -> output
    builder.MakeScalarInitializer<float>("half", half);
    builder.AddNode("Mul_half",
                    "Mul",
                    {"mul_out", "half"},
                    {"output"},
                    kOnnxDomain);

    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildGeluPattern3TestCase(const TestInputDef<float>& input_def, bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;  // 1 / sqrt(2)
    constexpr float half = 0.5f;

    builder.graph_->set_name(use_mul ? "gelu_pattern3_mul_graph" : "gelu_pattern3_graph");

    // input
    MakeTestInput<float>(builder, "input", input_def);

    // root -> Div(sqrt2) or Mul(1/sqrt2) -> norm_out
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {"input", "inv_sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {"input", "sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    }

    // norm_out -> Erf -> erf_out
    builder.AddNode("Erf",
                    "Erf",
                    {"norm_out"},
                    {"erf_out"},
                    kOnnxDomain);

    // erf_out * 0.5 -> mul_out
    builder.MakeScalarInitializer<float>("half", half);
    builder.AddNode("Mul_half",
                    "Mul",
                    {"erf_out", "half"},
                    {"mul_out"},
                    kOnnxDomain);

    // mul_out + 0.5 -> add_out
    builder.MakeScalarInitializer<float>("half2", half);
    builder.AddNode("Add_half",
                    "Add",
                    {"mul_out", "half2"},
                    {"add_out"},
                    kOnnxDomain);

    // root * add_out -> output
    builder.AddNode("Mul_out",
                    "Mul",
                    {"input", "add_out"},
                    {"output"},
                    kOnnxDomain);

    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildGeluPattern4TestCase(const TestInputDef<float>& input_def, bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;  // 1 / sqrt(2)
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name(use_mul ? "gelu_pattern4_mul_graph" : "gelu_pattern4_graph");

    // input
    MakeTestInput<float>(builder, "input", input_def);

    // root -> Div(sqrt2) or Mul(1/sqrt2) -> norm_out
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {"input", "inv_sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {"input", "sqrt2"},
                      {"norm_out"},
                      kOnnxDomain);
    }

    // norm_out -> Erf -> erf_out
    builder.AddNode("Erf",
                    "Erf",
                    {"norm_out"},
                    {"erf_out"},
                    kOnnxDomain);

    // erf_out -> Add(1.0) -> add_out
    builder.MakeScalarInitializer<float>("one", one);
    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    // add_out * 0.5 -> mul_half_out  (0.5 applied first)
    builder.MakeScalarInitializer<float>("half", half);
    builder.AddNode("Mul_half",
                    "Mul",
                    {"add_out", "half"},
                    {"mul_half_out"},
                    kOnnxDomain);

    // root * mul_half_out -> output  (root skip connection on the FINAL Mul)
    builder.AddNode("Mul_input",
                    "Mul",
                    {"input", "mul_half_out"},
                    {"output"},
                    kOnnxDomain);

    builder.MakeOutput("output");
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQGeluPattern1TestCase(const TestInputDef<float>& input_def,
                                                                 bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder,
                              std::vector<QuantParams<QuantType>>& output_qparams) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name(use_mul ? "qdq_gelu_pattern1_mul_graph" : "qdq_gelu_pattern1_graph");

    // input
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    // Constants: float initializers (no QDQ to keep pattern operators as SingleNode)
    builder.MakeScalarInitializer<float>("one", one);
    builder.MakeScalarInitializer<float>("half", half);

    // GELU Pattern 1:
    // input -> Div/Mul(sqrt2 or 1/sqrt2) -> Erf -> Add(one) -> Mul(with (input * half))
    std::string norm_out = "div_out";
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {input_qdq, "inv_sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {input_qdq, "sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    }

    // Erf operates on float (no QDQ around it)
    builder.AddNode("Erf",
                    "Erf",
                    {norm_out},
                    {"erf_out"},
                    kOnnxDomain);

    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    builder.AddNode("Mul_half",
                    "Mul",
                    {input_qdq, "half"},
                    {"mul_half_out"},
                    kOnnxDomain);

    builder.AddNode("Mul_out",
                    "Mul",
                    {"add_out", "mul_half_out"},
                    {"Y"},
                    kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQGeluPattern2TestCase(const TestInputDef<float>& input_def,
                                                                 bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder,
                              std::vector<QuantParams<QuantType>>& output_qparams) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name(use_mul ? "qdq_gelu_pattern2_mul_graph" : "qdq_gelu_pattern2_graph");

    // input
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    // Constants: float initializers (no QDQ to keep pattern operators as SingleNode)
    builder.MakeScalarInitializer<float>("one", one);
    builder.MakeScalarInitializer<float>("half", half);

    // GELU Pattern 2:
    // input -> Div/Mul(sqrt2 or 1/sqrt2) -> Erf -> Add(one) -> Mul(with input) -> Mul(half)
    std::string norm_out = "div_out";
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {input_qdq, "inv_sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {input_qdq, "sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    }

    // Erf operates on float (no QDQ around it)
    builder.AddNode("Erf",
                    "Erf",
                    {norm_out},
                    {"erf_out"},
                    kOnnxDomain);

    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    builder.AddNode("Mul_input",
                    "Mul",
                    {input_qdq, "add_out"},
                    {"mul_out"},
                    kOnnxDomain);

    builder.AddNode("Mul_half",
                    "Mul",
                    {"mul_out", "half"},
                    {"Y"},
                    kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQGeluPattern3TestCase(const TestInputDef<float>& input_def,
                                                                 bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder,
                              std::vector<QuantParams<QuantType>>& output_qparams) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;
    constexpr float half = 0.5f;

    builder.graph_->set_name(use_mul ? "qdq_gelu_pattern3_mul_graph" : "qdq_gelu_pattern3_graph");

    // input
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    // Constants: float initializers (no QDQ to keep pattern operators as SingleNode)
    builder.MakeScalarInitializer<float>("half", half);
    builder.MakeScalarInitializer<float>("half2", half);

    // input -> Div/Mul(sqrt2 or 1/sqrt2) -> Erf -> Mul(0.5) -> Add(0.5) -> Mul(input)
    std::string norm_out = "div_out";
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt_2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {input_qdq, "inv_sqrt_2"},
                      {norm_out},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {input_qdq, "sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    }

    // Erf operates on float (no QDQ around it)
    builder.AddNode("Erf",
                    "Erf",
                    {norm_out},
                    {"erf_out"},
                    kOnnxDomain);

    // ErfMul Pattern: Mul(erf_out, 0.5) -> Add(0.5) -> Mul(input)
    builder.AddNode("Mul_half",
                    "Mul",
                    {"erf_out", "half"},
                    {"mul_out"},
                    kOnnxDomain);

    builder.AddNode("Add_half",
                    "Add",
                    {"mul_out", "half2"},
                    {"add_out"},
                    kOnnxDomain);

    builder.AddNode("Mul_out",
                    "Mul",
                    {input_qdq, "add_out"},
                    {"Y"},
                    kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQGeluPattern4TestCase(const TestInputDef<float>& input_def,
                                                                 bool use_mul = false) {
  return [input_def, use_mul](ModelTestBuilder& builder,
                              std::vector<QuantParams<QuantType>>& output_qparams) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float inv_sqrt_2 = 0.7071067690849304f;
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name(use_mul ? "qdq_gelu_pattern4_mul_graph" : "qdq_gelu_pattern4_graph");

    // input
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    // Constants: float initializers (no QDQ to keep pattern operators as SingleNode)
    builder.MakeScalarInitializer<float>("one", one);
    builder.MakeScalarInitializer<float>("half", half);

    // GELU Pattern 4:
    // input -> Div/Mul(sqrt2 or 1/sqrt2) -> Erf -> Add(one) -> Mul(half) -> Mul(input)
    std::string norm_out = "div_out";
    if (use_mul) {
      builder.MakeScalarInitializer<float>("inv_sqrt2", inv_sqrt_2);
      builder.AddNode("Mul_inv_sqrt2",
                      "Mul",
                      {input_qdq, "inv_sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    } else {
      builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
      builder.AddNode("Div_sqrt2",
                      "Div",
                      {input_qdq, "sqrt2"},
                      {norm_out},
                      kOnnxDomain);
    }

    // Erf operates on float (no QDQ around it)
    builder.AddNode("Erf",
                    "Erf",
                    {norm_out},
                    {"erf_out"},
                    kOnnxDomain);

    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    // 0.5 applied on the first Mul after Add.
    builder.AddNode("Mul_half",
                    "Mul",
                    {"add_out", "half"},
                    {"mul_half_out"},
                    kOnnxDomain);

    // Root skip connection on the final Mul.
    builder.AddNode("Mul_input",
                    "Mul",
                    {input_qdq, "mul_half_out"},
                    {"Y"},
                    kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQGeluPatternWithInternalQDQ(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder,
                     std::vector<QuantParams<QuantType>>& output_qparams) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name("qdq_gelu_internal_qdq_graph");

    // input
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    // Constants with QDQ
    builder.MakeScalarInitializer<float>("one", one);
    builder.MakeScalarInitializer<float>("half", half);
    builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);
    const std::string one_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_one", "one", input_qparams.scale, input_qparams.zero_point);
    const std::string half_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_half", "half", input_qparams.scale, input_qparams.zero_point);
    const std::string sqrt2_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_sqrt2", "sqrt2", input_qparams.scale, input_qparams.zero_point);

    // Div node
    builder.AddNode("Div_sqrt2",
                    "Div",
                    {input_qdq, sqrt2_qdq},
                    {"div_out"},
                    kOnnxDomain);

    // INTERNAL QDQ around Erf (this makes Erf a QDQGroup and should prevent fusion)
    const std::string erf_in_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_erf_in", "div_out", input_qparams.scale, input_qparams.zero_point);

    builder.AddNode("Erf",
                    "Erf",
                    {erf_in_qdq},
                    {"erf_out"},
                    kOnnxDomain);

    const std::string erf_out_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_erf_out", "erf_out", input_qparams.scale, input_qparams.zero_point);

    builder.AddNode("Add_one",
                    "Add",
                    {erf_out_qdq, one_qdq},
                    {"add_out"},
                    kOnnxDomain);

    const std::string add_out_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_add_out", "add_out", input_qparams.scale, input_qparams.zero_point);

    builder.AddNode("Mul_half",
                    "Mul",
                    {input_qdq, half_qdq},
                    {"mul_half_out"},
                    kOnnxDomain);

    const std::string mul_half_out_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_mul_half_out", "mul_half_out",
                                  input_qparams.scale, input_qparams.zero_point);

    builder.AddNode("Mul_out",
                    "Mul",
                    {add_out_qdq, mul_half_out_qdq},
                    {"Y"},
                    kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

template <typename QuantType>
inline GetTestQDQModelFn<QuantType> BuildQDQGeluPatternWithWrongSkipConnection(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder,
                     std::vector<QuantParams<QuantType>>& output_qparams) -> void {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;

    builder.graph_->set_name("qdq_gelu_wrong_skip_graph");

    // input
    MakeTestInput(builder, "input", input_def);
    const QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(input_def);
    const std::string input_qdq =
        AddQDQNodePair<QuantType>(builder, "qdq_in", "input", input_qparams.scale, input_qparams.zero_point);

    // Constants: float initializers
    builder.MakeScalarInitializer<float>("one", one);
    builder.MakeScalarInitializer<float>("half", half);
    builder.MakeScalarInitializer<float>("sqrt2", sqrt_2);

    // GELU-like Pattern 1 BUT with wrong skip connection:
    // Instead of using input for skip, we use a different tensor (div_out)
    builder.AddNode("Div_sqrt2",
                    "Div",
                    {input_qdq, "sqrt2"},
                    {"div_out"},
                    kOnnxDomain);

    builder.AddNode("Erf",
                    "Erf",
                    {"div_out"},
                    {"erf_out"},
                    kOnnxDomain);

    builder.AddNode("Add_one",
                    "Add",
                    {"erf_out", "one"},
                    {"add_out"},
                    kOnnxDomain);

    // WRONG: Using div_out instead of input for the skip connection
    builder.AddNode("Mul_wrong_skip",
                    "Mul",
                    {"div_out", "half"},  // Should be input_qdq, not div_out
                    {"mul_half_out"},
                    kOnnxDomain);

    builder.AddNode("Mul_out",
                    "Mul",
                    {"add_out", "mul_half_out"},
                    {"Y"},
                    kOnnxDomain);

    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y",
                                                     output_qparams[0].scale, output_qparams[0].zero_point);
  };
}

// Builds the canonical tanh-GELU approximation pattern (float32):
//
//  [x] --+-> Mul(x,x) -> Mul(x²,x) -> Mul(0.044715) --+
//        |                                              v
//        +--------------------------------------------> Add -> Mul(sqrt2pi) -> Tanh -> Add(1) -> Mul(x) -> Mul(0.5) ==>
//
// Equation: 0.5 * x * (1 + Tanh(sqrt(2/pi) * (x + 0.044715 * x³)))

// Same as BuildTanhGeluTestCase but with commutative-input orderings swapped at two places
// that exercise the matcher's `for i` (add_inner branch index) and `for j` (mul_x3 child order):
//
//  add_inner   : Add(0.044715*x³, x)  — cubic branch is input[0] instead of input[1]  (for i loop)
//  mul_x3      : Mul(x, x²)           — x is input[0] instead of input[1]              (for j loop)

// Builds the tanh-GELU pattern using fp16 scalar constants.
// GetScalarConstantValue supports FLOAT16 element type, so fusion must also fire for fp16 models.

inline GetTestModelFn BuildTanhGeluTestCase(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder) -> void {
    constexpr float k0044715 = 0.044715f;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kOne = 1.0f;
    constexpr float kHalf = 0.5f;

    builder.graph_->set_name("tanh_gelu_graph");
    MakeTestInput<float>(builder, "input", input_def);

    builder.AddNode("Mul_x2", "Mul", {"input", "input"}, {"x2_out"}, kOnnxDomain);
    builder.AddNode("Mul_x3", "Mul", {"x2_out", "input"}, {"x3_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("c0044715", k0044715);
    builder.AddNode("Mul_0044715", "Mul", {"x3_out", "c0044715"}, {"mul_0044715_out"}, kOnnxDomain);

    // Canonical Add: Add(input, 0.044715*x³)  — x is input[0], cubic branch is input[1]
    builder.AddNode("Add_inner", "Add", {"input", "mul_0044715_out"}, {"add_inner_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("sqrt2pi", kSqrt2OverPi);
    builder.AddNode("Mul_coeff", "Mul", {"add_inner_out", "sqrt2pi"}, {"mul_coeff_out"}, kOnnxDomain);

    builder.AddNode("Tanh", "Tanh", {"mul_coeff_out"}, {"tanh_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("one", kOne);
    builder.AddNode("Add_one", "Add", {"tanh_out", "one"}, {"add_one_out"}, kOnnxDomain);

    builder.AddNode("Mul_x", "Mul", {"input", "add_one_out"}, {"mul_x_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("half", kHalf);
    builder.AddNode("Mul_half", "Mul", {"mul_x_out", "half"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildTanhGeluTestCaseSwappedInputs(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder) -> void {
    constexpr float k0044715 = 0.044715f;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kOne = 1.0f;
    constexpr float kHalf = 0.5f;

    builder.graph_->set_name("tanh_gelu_swapped_graph");
    MakeTestInput<float>(builder, "input", input_def);

    builder.AddNode("Mul_x2", "Mul", {"input", "input"}, {"x2_out"}, kOnnxDomain);

    // for j: Mul(x, x²) — x in slot 0, x² in slot 1 (swapped vs canonical Mul(x²,x))
    builder.AddNode("Mul_x3", "Mul", {"input", "x2_out"}, {"x3_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("c0044715", k0044715);
    builder.AddNode("Mul_0044715", "Mul", {"x3_out", "c0044715"}, {"mul_0044715_out"}, kOnnxDomain);

    // for i: Add(0.044715*x³, x) — cubic branch is input[0] (swapped vs canonical Add(x, 0.044715*x³))
    builder.AddNode("Add_inner", "Add", {"mul_0044715_out", "input"}, {"add_inner_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("sqrt2pi", kSqrt2OverPi);
    builder.AddNode("Mul_coeff", "Mul", {"add_inner_out", "sqrt2pi"}, {"mul_coeff_out"}, kOnnxDomain);

    builder.AddNode("Tanh", "Tanh", {"mul_coeff_out"}, {"tanh_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("one", kOne);
    builder.AddNode("Add_one", "Add", {"tanh_out", "one"}, {"add_one_out"}, kOnnxDomain);

    builder.AddNode("Mul_x", "Mul", {"input", "add_one_out"}, {"mul_x_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("half", kHalf);
    builder.AddNode("Mul_half", "Mul", {"mul_x_out", "half"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildTanhGeluTestCaseFp16(const TestInputDef<float>& float_input_def) {
  return [float_input_def](ModelTestBuilder& builder) -> void {
    const Ort::Float16_t k0044715 = static_cast<Ort::Float16_t>(0.044715f);
    const Ort::Float16_t kSqrt2OverPi = static_cast<Ort::Float16_t>(0.7978845608f);
    const Ort::Float16_t kOne = static_cast<Ort::Float16_t>(1.0f);
    const Ort::Float16_t kHalf = static_cast<Ort::Float16_t>(0.5f);

    builder.graph_->set_name("tanh_gelu_fp16_graph");
    const TestInputDef<Ort::Float16_t> input_def = ConvertToFP16InputDef(float_input_def);
    MakeTestInput<Ort::Float16_t>(builder, "input", input_def);

    builder.AddNode("Mul_x2", "Mul", {"input", "input"}, {"x2_out"}, kOnnxDomain);
    builder.AddNode("Mul_x3", "Mul", {"x2_out", "input"}, {"x3_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<Ort::Float16_t>("c0044715", k0044715);
    builder.AddNode("Mul_0044715", "Mul", {"x3_out", "c0044715"}, {"mul_0044715_out"}, kOnnxDomain);

    builder.AddNode("Add_inner", "Add", {"input", "mul_0044715_out"}, {"add_inner_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<Ort::Float16_t>("sqrt2pi", kSqrt2OverPi);
    builder.AddNode("Mul_coeff", "Mul", {"add_inner_out", "sqrt2pi"}, {"mul_coeff_out"}, kOnnxDomain);

    builder.AddNode("Tanh", "Tanh", {"mul_coeff_out"}, {"tanh_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<Ort::Float16_t>("one", kOne);
    builder.AddNode("Add_one", "Add", {"tanh_out", "one"}, {"add_one_out"}, kOnnxDomain);

    builder.AddNode("Mul_x", "Mul", {"input", "add_one_out"}, {"mul_x_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<Ort::Float16_t>("half", kHalf);
    builder.AddNode("Mul_half", "Mul", {"mul_x_out", "half"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildTanhGeluWrongCoeffTestCase(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder) -> void {
    constexpr float kWrongCoeff = 0.1f;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kOne = 1.0f;
    constexpr float kHalf = 0.5f;

    builder.graph_->set_name("tanh_gelu_wrong_coeff_graph");
    MakeTestInput<float>(builder, "input", input_def);

    builder.AddNode("Mul_x2", "Mul", {"input", "input"}, {"x2_out"}, kOnnxDomain);
    builder.AddNode("Mul_x3", "Mul", {"x2_out", "input"}, {"x3_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("wrong_coeff", kWrongCoeff);
    builder.AddNode("Mul_wrong", "Mul", {"x3_out", "wrong_coeff"}, {"mul_wrong_out"}, kOnnxDomain);
    builder.AddNode("Add_inner", "Add", {"input", "mul_wrong_out"}, {"add_inner_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("sqrt2pi", kSqrt2OverPi);
    builder.AddNode("Mul_coeff", "Mul", {"add_inner_out", "sqrt2pi"}, {"mul_coeff_out"}, kOnnxDomain);
    builder.AddNode("Tanh", "Tanh", {"mul_coeff_out"}, {"tanh_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("one", kOne);
    builder.AddNode("Add_one", "Add", {"tanh_out", "one"}, {"add_one_out"}, kOnnxDomain);
    builder.AddNode("Mul_x", "Mul", {"input", "add_one_out"}, {"mul_x_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("half", kHalf);
    builder.AddNode("Mul_half", "Mul", {"mul_x_out", "half"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildTanhGeluSharedIntermediateTestCase(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder) -> void {
    constexpr float k0044715 = 0.044715f;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kOne = 1.0f;
    constexpr float kHalf = 0.5f;

    builder.graph_->set_name("tanh_gelu_shared_graph");
    MakeTestInput<float>(builder, "input", input_def);

    // x² is shared: consumed by both Mul(x²,x) and the extra Relu below.
    builder.AddNode("Mul_x2", "Mul", {"input", "input"}, {"x2_out"}, kOnnxDomain);

    // Extra consumer of x² — prevents fusion.
    builder.AddNode("Relu_extra", "Relu", {"x2_out"}, {"extra_out"}, kOnnxDomain);
    builder.MakeOutput("extra_out");

    builder.AddNode("Mul_x3", "Mul", {"x2_out", "input"}, {"x3_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("c0044715", k0044715);
    builder.AddNode("Mul_0044715", "Mul", {"x3_out", "c0044715"}, {"mul_0044715_out"}, kOnnxDomain);
    builder.AddNode("Add_inner", "Add", {"input", "mul_0044715_out"}, {"add_inner_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("sqrt2pi", kSqrt2OverPi);
    builder.AddNode("Mul_coeff", "Mul", {"add_inner_out", "sqrt2pi"}, {"mul_coeff_out"}, kOnnxDomain);
    builder.AddNode("Tanh", "Tanh", {"mul_coeff_out"}, {"tanh_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("one", kOne);
    builder.AddNode("Add_one", "Add", {"tanh_out", "one"}, {"add_one_out"}, kOnnxDomain);
    builder.AddNode("Mul_x", "Mul", {"input", "add_one_out"}, {"mul_x_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("half", kHalf);
    builder.AddNode("Mul_half", "Mul", {"mul_x_out", "half"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildTanhGeluSharedForwardIntermediateTestCase(const TestInputDef<float>& input_def) {
  return [input_def](ModelTestBuilder& builder) -> void {
    constexpr float k0044715 = 0.044715f;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kOne = 1.0f;
    constexpr float kHalf = 0.5f;

    builder.graph_->set_name("tanh_gelu_forward_shared_graph");
    MakeTestInput<float>(builder, "input", input_def);

    builder.AddNode("Mul_x2", "Mul", {"input", "input"}, {"x2_out"}, kOnnxDomain);
    builder.AddNode("Mul_x3", "Mul", {"x2_out", "input"}, {"x3_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("c0044715", k0044715);
    builder.AddNode("Mul_0044715", "Mul", {"x3_out", "c0044715"}, {"mul_0044715_out"}, kOnnxDomain);
    builder.AddNode("Add_inner", "Add", {"input", "mul_0044715_out"}, {"add_inner_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("sqrt2pi", kSqrt2OverPi);
    builder.AddNode("Mul_coeff", "Mul", {"add_inner_out", "sqrt2pi"}, {"mul_coeff_out"}, kOnnxDomain);
    builder.AddNode("Tanh", "Tanh", {"mul_coeff_out"}, {"tanh_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("one", kOne);
    builder.AddNode("Add_one", "Add", {"tanh_out", "one"}, {"add_one_out"}, kOnnxDomain);

    // Extra consumer of add_one_out — prevents fusion of the forward tail.
    builder.AddNode("Relu_extra", "Relu", {"add_one_out"}, {"extra_out"}, kOnnxDomain);
    builder.MakeOutput("extra_out");

    builder.AddNode("Mul_x", "Mul", {"input", "add_one_out"}, {"mul_x_out"}, kOnnxDomain);
    builder.MakeScalarInitializer<float>("half", kHalf);
    builder.AddNode("Mul_half", "Mul", {"mul_x_out", "half"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

inline GetTestModelFn BuildGeluTraceTestCase() {
  return [](ModelTestBuilder& builder) {
    constexpr float sqrt_2 = 1.4142135381698608f;
    constexpr float half = 0.5f;
    constexpr float one = 1.0f;
    builder.MakeInput<float>("input", {1, 2, 8}, GetFloatDataInRange(-3.0f, 3.0f, 16));
    builder.MakeScalarInitializer<float>("half_const", half);
    builder.AddNode("Mul_half", "Mul", {"input", "half_const"}, {"mul_half_out"});
    builder.MakeScalarInitializer<float>("sqrt2_const", sqrt_2);
    builder.AddNode("Div_sqrt2", "Div", {"input", "sqrt2_const"}, {"div_out"});
    builder.AddNode("Erf_node", "Erf", {"div_out"}, {"erf_out"});
    builder.MakeScalarInitializer<float>("one_const", one);
    builder.AddNode("Add_one", "Add", {"erf_out", "one_const"}, {"add_out"});
    builder.AddNode("Mul_out", "Mul", {"add_out", "mul_half_out"}, {"Y"});
    builder.MakeOutput("Y");
  };
}

}  // namespace gelu_test
}  // namespace test
}  // namespace onnxruntime
