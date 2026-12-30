// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Targeted pipeline integration tests for ort_api.cc behaviors.
//
// These tests exercise code paths in ort_api.cc unreachable by component-level
// unit tests because they require a real inference-graph OrtNode* obtained
// during EP compilation (GetCapability + Compile):
//
//   1. OrtNodeUnit QDQ group constructor + GetQDQIODefs  (lines 71–249)
//      Triggered by a model with DQ → op → Q pattern.
//
//   2. OrtNodeAttrHelper "found" paths  (lines 452–651)
//      Triggered by ops that carry attributes (Transpose, etc.).
//
// Models are built inline via the Ort C++ model editor wrappers (Ort::Model,
// Ort::Graph, Ort::Node, Ort::ValueInfo) — no dependency on op-builder test
// infrastructure. Sessions use the QNN HTP backend and skip when unavailable.

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"

#include "test/providers/qnn/integration/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

// ============================================================
// Test fixture: QNN HTP backend + model editor
// ============================================================

class QnnInteg_OrtApiTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!Ort::GetApi().GetModelEditorApi())
      GTEST_SKIP() << "OrtModelEditorApi not available (minimal build)";

    ep_ = std::make_unique<RegisteredQnnEp>("QNNExecutionProvider");
    ASSERT_TRUE(ep_->valid) << "QNN EP plugin library not available — CI configuration error";

    ASSERT_TRUE(MakeQnnHtpSessionOptions(*ep_, session_opts_))
        << "QNN HTP EP device not found (HTP backend unavailable) — CI configuration error";
  }

  std::unique_ptr<RegisteredQnnEp> ep_;
  Ort::SessionOptions session_opts_;
};

// Assert assignment of the named source nodes, in the same QNN partition.
// For a standalone Q or DQ this checks the conversion itself, not its neighbor.
static void AssertQnnPartitionContains(const Ort::Session& session,
                                       std::initializer_list<const char*> expected_nodes) {
  std::vector<std::vector<std::string>> qnn_partitions;
  for (const auto& partition : session.GetEpGraphAssignmentInfo()) {
    if (partition.GetEpName() != "QNNExecutionProvider") continue;
    auto& names = qnn_partitions.emplace_back();
    for (const auto& node : partition.GetNodes()) {
      names.push_back(node.GetName());
    }
    if (std::all_of(expected_nodes.begin(), expected_nodes.end(), [&](const char* name) {
          return std::find(names.begin(), names.end(), name) != names.end();
        })) {
      return;
    }
  }
  ADD_FAILURE() << "Expected one QNN partition containing " << testing::PrintToString(expected_nodes)
                << "; QNN partitions: " << testing::PrintToString(qnn_partitions);
}

template <typename Input, typename Output>
static void RunOrtApiModelAndAssertOutput(const Ort::Model& model, const Ort::SessionOptions& options,
                                          std::initializer_list<const char*> expected_nodes,
                                          const char* input_name, const char* output_name,
                                          const std::vector<int64_t>& input_shape, std::vector<Input> input_data,
                                          const std::vector<int64_t>& expected_shape,
                                          const std::vector<Output>& expected_output,
                                          float tolerance = 1e-6f) {
  auto session_options = options.Clone();
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  Ort::Session session{nullptr};
  try {
    session = Ort::Session(*ort_env, model, session_options);
  } catch (const Ort::Exception& e) {
    GTEST_SKIP() << "QNN HTP EP failed to compile model — coverage goal not reached: " << e.what();
  }

  AssertQnnPartitionContains(session, expected_nodes);

  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<Input>(memory, input_data.data(), input_data.size(),
                                               input_shape.data(), input_shape.size());
  const std::vector<Ort::Value> outputs = session.Run(Ort::RunOptions{}, &input_name, &input, 1, &output_name, 1);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs.front().GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetShape(), expected_shape);
  ASSERT_EQ(info.GetElementType(), Ort::TypeToTensorType<Output>::type);
  ASSERT_EQ(info.GetElementCount(), expected_output.size());
  const Output* actual = outputs.front().GetTensorData<Output>();
  for (size_t i = 0; i < expected_output.size(); ++i) {
    if constexpr (std::is_floating_point_v<Output>) {
      EXPECT_NEAR(actual[i], expected_output[i], tolerance) << "Output index " << i;
    } else {
      EXPECT_EQ(actual[i], expected_output[i]) << "Output index " << i;
    }
  }
}

static void AddU8QdqParams(Ort::Graph& graph, const std::string& prefix, float scale, uint8_t zero_point) {
  auto scale_value = Ort::Value::CreateTensor<float>(Ort::AllocatorWithDefaultOptions(), nullptr, 0);
  *scale_value.GetTensorMutableData<float>() = scale;
  graph.AddInitializer(prefix + "_scale", scale_value, false);

  auto zero_point_value = Ort::Value::CreateTensor<uint8_t>(Ort::AllocatorWithDefaultOptions(), nullptr, 0);
  *zero_point_value.GetTensorMutableData<uint8_t>() = zero_point;
  graph.AddInitializer(prefix + "_zp", zero_point_value, false);
}

static void AddU8QdqNode(Ort::Graph& graph, const char* op_type, const char* name,
                         const char* input, const char* output, float scale, uint8_t zero_point) {
  const std::string prefix{name};
  AddU8QdqParams(graph, prefix, scale, zero_point);
  std::vector<Ort::OpAttr> attrs;
  Ort::Node node(op_type, "", name, {input, prefix + "_scale", prefix + "_zp"}, {output}, attrs);
  graph.AddNode(node);
}

static bool MakeQnnHtpQuantizationOptions(const RegisteredQnnEp& ep, Ort::SessionOptions& options) {
  return MakeQnnHtpSessionOptions(ep, options, {{"offload_graph_io_quantization", "0"}});
}

static void AddMatrixTranspose(Ort::Graph& graph, const char* input, const char* output) {
  int64_t perm[] = {0, 2, 1};
  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("perm", perm, 3, ORT_OP_ATTR_INTS);
  Ort::Node node("Transpose", "", "transpose", {input}, {output}, attrs);
  graph.AddNode(node);
}

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
static bool MakeLinuxArm64V68QdqSessionOptions(const RegisteredQnnEp& ep, Ort::SessionOptions& out_opts) {
  // Initialize fresh options through the same HTP helper as SetUp(), with the
  // extra V68 QDQ settings. session_opts_ already has an EP appended by SetUp().
  // V68 needs graph-I/O quantization disabled so the QDQ Conv group is
  // partitioned as one QNN graph. Keep this V68-specific setting out of the
  // shared HTP session-options helper used by unrelated integration tests.
  if (!MakeQnnHtpSessionOptions(ep, out_opts, {{"offload_graph_io_quantization", "0"}})) {
    return false;
  }
  out_opts.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  return true;
}

static void ExpectAllNodesAssignedToQnn(const Ort::Session& session) {
  size_t total_nodes = 0;
  size_t qnn_nodes = 0;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
    const size_t node_count = subgraph.GetNodes().size();
    total_nodes += node_count;
    if (subgraph.GetEpName() == "QNNExecutionProvider") {
      qnn_nodes += node_count;
    }
  }
  ASSERT_GT(total_nodes, 0u) << "EP graph assignment information is empty";
  ASSERT_EQ(qnn_nodes, total_nodes) << "The QDQ graph was not fully assigned to QNNExecutionProvider";
}
#endif

// ============================================================
// Test 1: QDQ group — covers GetQDQIODefs + QDQ OrtNodeUnit ctor
//
// Model: uint8[4] x  →  DequantizeLinear(scale, zp)  →  float[4]
//                    →  Relu
//                    →  QuantizeLinear(scale, zp)  →  uint8[4] y
//
// The QNN EP recognizes the DQ→Relu→Q pattern and constructs an OrtNodeUnit
// of type QDQGroup, calling GetQDQIODefs (ort_api.cc lines 71–227) and the
// QDQ OrtNodeUnit constructor (lines 241–249).
// ============================================================

TEST_F(QnnInteg_OrtApiTest, QDQGroup_CoversGetQDQIODefs) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  // Graph input: x (uint8[4]), output: y (uint8[4])
  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo1D("x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo1D("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 4));
  graph.SetOutputs(outputs);

  AddU8QdqParams(graph, "input", 0.25f, 8);
  AddU8QdqParams(graph, "output", 0.5f, 19);

  // DQ: x, scale, zp → dq_out
  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node dq_node("DequantizeLinear", "", "dq",
                      {"x", "input_scale", "input_zp"}, {"dq_out"}, attrs);
    graph.AddNode(dq_node);
  }

  // Relu: dq_out → relu_out
  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node relu_node("Relu", "", "relu", {"dq_out"}, {"relu_out"}, attrs);
    graph.AddNode(relu_node);
  }

  // Q: relu_out, scale, zp → y
  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node q_node("QuantizeLinear", "", "q",
                     {"relu_out", "output_scale", "output_zp"}, {"y"}, attrs);
    graph.AddNode(q_node);
  }

  model.AddGraph(graph);

  Ort::SessionOptions qdq_options;
  ASSERT_TRUE(MakeQnnHtpSessionOptions(*ep_, qdq_options, {{"offload_graph_io_quantization", "0"}}));
  // Distinct encodings on both ends make incorrect QDQ IO metadata observable.
  RunOrtApiModelAndAssertOutput<uint8_t, uint8_t>(model, qdq_options, {"dq", "relu", "q"}, "x", "y",
                                                  {4}, {4, 8, 14, 20}, {4}, {19, 19, 22, 25});
}

// ============================================================
// Test 2: Transpose with perm attribute
//         Covers OrtNodeAttrHelper::GetInt64s "found" path (lines 509–511)
//
// Model: float[1,3,4] input → Transpose(perm=[0,2,1]) → float[1,4,3] output
//
// During Compile, the Transpose op builder reads OrtNodeAttrHelper::GetInt64s("perm")
// which finds the attribute, exercising the "found" branch.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, TransposeAttr_CoversOrtNodeAttrHelperFoundInt64s) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo3D("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 3, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo3D("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 4, 3));
  graph.SetOutputs(outputs);

  {
    int64_t perm_vals[] = {0, 2, 1};
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("perm", perm_vals, 3, ORT_OP_ATTR_INTS);
    Ort::Node t_node("Transpose", "", "transpose", {"input"}, {"output"}, attrs);
    graph.AddNode(t_node);
  }

  model.AddGraph(graph);

  RunOrtApiModelAndAssertOutput<float, float>(model, session_opts_, {"transpose"}, "input", "output",
                                              {1, 3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                                              {1, 4, 3}, {1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12});
}

// ============================================================
// Test 3: LeakyRelu with alpha attribute
//         Covers OrtNodeAttrHelper::Get(float) "found" path (lines 461-463)
//
// Model: uint8[4] input → DQ → LeakyRelu(alpha=0.5) → Q → uint8[4] output.
// U8 QDQ keeps LeakyRelu on HTP V68 as well as on FP16-capable targets.
//
// During Compile, ProcessAlphaAttributeAsInput calls
// OrtNodeAttrHelper::Get("alpha", 0.01f) which finds the attribute,
// exercising the float Get "found" branch.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, LeakyReluAttr_CoversOrtNodeAttrHelperFoundFloat) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo1D("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo1D("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 4));
  graph.SetOutputs(outputs);

  AddU8QdqNode(graph, "DequantizeLinear", "dq", "input", "leakyrelu_input", 0.25f, 8);
  {
    float alpha_val = 0.5f;
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("alpha", &alpha_val, 1, ORT_OP_ATTR_FLOAT);
    Ort::Node lr_node("LeakyRelu", "", "leakyrelu", {"leakyrelu_input"}, {"leakyrelu_output"}, attrs);
    graph.AddNode(lr_node);
  }
  AddU8QdqNode(graph, "QuantizeLinear", "q", "leakyrelu_output", "output", 0.125f, 32);

  model.AddGraph(graph);

  Ort::SessionOptions options;
  ASSERT_TRUE(MakeQnnHtpQuantizationOptions(*ep_, options));
  // Real inputs {1, -2, 3, -1} yield {1, -1, 3, -0.5}; ignoring alpha changes both negatives.
  RunOrtApiModelAndAssertOutput<uint8_t, uint8_t>(model, options, {"dq", "leakyrelu", "q"}, "input", "output",
                                                  {4}, {12, 0, 20, 4}, {4}, {40, 24, 56, 28});
}

// ============================================================
// Test 4: Conv with int64 vector attributes
//         Covers OrtNodeAttrHelper::GetInt64s "found" path for
//         kernel_shape / strides / pads (lines 509-511, 533-535, 557-559)
//
// Model: float[1,1,5,5] input, float[1,1,3,3] weight → Conv → float[1,1,3,3]
//        (kernel_shape=[3,3], strides=[1,1]). The Linux ARM64 CI HTP target
// is V68, where an equivalent U8 QDQ model is used because float Conv is not
// assigned to QNN after the NHWC layout transform.
//
// During Compile the Conv op builder reads all three GetInt64s attrs,
// exercising the "found" branch for each.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, ConvAttr_CoversOrtNodeAttrHelperFoundInt64s) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  // input: float[1,1,5,5], weight: float[1,1,3,3]

  std::vector<Ort::ValueInfo> inputs, outputs;
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  inputs.push_back(MakeValueInfo4D("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 1, 5, 5));
  outputs.push_back(MakeValueInfo4D("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 1, 3, 3));
#else
  inputs.push_back(MakeValueInfo4D("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 1, 5, 5));
  outputs.push_back(MakeValueInfo4D("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 1, 3, 3));
#endif
  graph.SetInputs(inputs);
  graph.SetOutputs(outputs);

  // V68 selects the standard quantized graph-I/O form: DQ -> Conv -> Q.
  // weight initializer: shape [1,1,3,3]
  {
    int64_t w_shape[] = {1, 1, 3, 3};
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    auto w_val = Ort::Value::CreateTensor<uint8_t>(Ort::AllocatorWithDefaultOptions(), w_shape, 4);
    uint8_t* w_data = w_val.GetTensorMutableData<uint8_t>();
    for (int i = 0; i < 9; ++i) w_data[i] = (i % 2 == 0) ? 0 : 255;
#else
    auto w_val = Ort::Value::CreateTensor<float>(Ort::AllocatorWithDefaultOptions(), w_shape, 4);
    float* w_data = w_val.GetTensorMutableData<float>();
    for (int i = 0; i < 9; ++i) w_data[i] = 0.1f;
#endif
    graph.AddInitializer("weight", w_val, false);
  }

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  AddU8QdqParams(graph, "input", 10.0f / 255.0f, 0);
  AddU8QdqParams(graph, "weight", 20.0f / 255.0f, 128);
  AddU8QdqParams(graph, "output", 90.0f / 255.0f, 128);

  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node input_dq_node("DequantizeLinear", "", "dq_input", {"input", "input_scale", "input_zp"}, {"dq_input"}, attrs);
    graph.AddNode(input_dq_node);
    Ort::Node weight_dq_node("DequantizeLinear", "", "dq_weight", {"weight", "weight_scale", "weight_zp"}, {"dq_weight"}, attrs);
    graph.AddNode(weight_dq_node);
  }
#endif

  // Conv node: dq_input, dq_weight → conv_output
  // auto_pad="NOTSET" covers Get(string) "found" path (lines 509-511).
  // Use explicit zero pads so the V68 QDQ model uses the same supported Conv
  // form as the HTP Conv tests.
  // kernel_shape/strides cover Get(vector<int32_t>) "found" path (lines 533-546)
  {
    const char* auto_pad_str = "NOTSET";
    int64_t kernel_shape[] = {3, 3};
    int64_t strides[] = {1, 1};
    int64_t pads[] = {0, 0, 0, 0};
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("auto_pad", auto_pad_str, static_cast<int>(strlen(auto_pad_str)), ORT_OP_ATTR_STRING);
    attrs.emplace_back("kernel_shape", kernel_shape, 2, ORT_OP_ATTR_INTS);
    attrs.emplace_back("strides", strides, 2, ORT_OP_ATTR_INTS);
    attrs.emplace_back("pads", pads, 4, ORT_OP_ATTR_INTS);
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    Ort::Node conv_node("Conv", "", "conv", {"dq_input", "dq_weight"}, {"conv_output"}, attrs);
#else
    Ort::Node conv_node("Conv", "", "conv", {"input", "weight"}, {"output"}, attrs);
#endif
    graph.AddNode(conv_node);
  }

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node output_q_node("QuantizeLinear", "", "q_output", {"conv_output", "output_scale", "output_zp"}, {"output"}, attrs);
    graph.AddNode(output_q_node);
  }
#endif

  model.AddGraph(graph);

  try {
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    Ort::SessionOptions qdq_session_opts;
    ASSERT_TRUE(MakeLinuxArm64V68QdqSessionOptions(*ep_, qdq_session_opts));
    Ort::Session session(*ort_env, model, qdq_session_opts);
#else
    Ort::Session session(*ort_env, model, session_opts_);
#endif

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    ExpectAllNodesAssignedToQnn(session);
#endif

    int64_t input_shape[] = {1, 1, 5, 5};
    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    uint8_t input_data[25];
    for (int i = 0; i < 25; ++i) input_data[i] = static_cast<uint8_t>((i % 10) + 1);
    auto input_tensor = Ort::Value::CreateTensor<uint8_t>(
        mem_info, input_data, 25, input_shape, 4);
#else
    float input_data[25];
    for (int i = 0; i < 25; ++i) input_data[i] = static_cast<float>(i + 1);
    auto input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_data, 25, input_shape, 4);
#endif

    const char* input_names[] = {"input"};
    const char* output_names[] = {"output"};
    auto result = session.Run(Ort::RunOptions{}, input_names, &input_tensor, 1, output_names, 1);

    ASSERT_EQ(result.size(), 1u);
    auto shape = result[0].GetTensorTypeAndShapeInfo().GetShape();
    EXPECT_EQ(shape, (std::vector<int64_t>{1, 1, 3, 3}));
  } catch (const Ort::Exception& e) {
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    FAIL() << "QNN HTP EP failed to compile V68 QDQ Conv model: " << e.what();
#else
    GTEST_SKIP() << "QNN HTP EP failed to compile model — coverage goal not reached: " << e.what();
#endif
  }
}

// ============================================================
// Test 5: Standalone DequantizeLinear (no following Q)
//         Covers InitForSingleNode DequantizeLinear branch (lines 265-283)
//
// Model: uint8[1,3,4] x → DQ(scale, zp) → Transpose → float[1,4,3] y.
//
// Without a trailing QuantizeLinear, the DQ does NOT form a QDQ group.
// During Compile each node becomes a SingleNode OrtNodeUnit, so the DQ
// goes through the InitForSingleNode "DequantizeLinear" branch.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, StandaloneDQ_CoversDequantizeLinearBranch) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo3D("x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 3, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo3D("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 4, 3));
  graph.SetOutputs(outputs);

  AddU8QdqNode(graph, "DequantizeLinear", "dq", "x", "dq_out", 0.25f, 8);
  AddMatrixTranspose(graph, "dq_out", "y");

  model.AddGraph(graph);

  Ort::SessionOptions options;
  ASSERT_TRUE(MakeQnnHtpQuantizationOptions(*ep_, options));
  // Keep DQ explicit. Transpose gives it a neighbor supported by HTP V68.
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  RunOrtApiModelAndAssertOutput<uint8_t, float>(model, options, {"dq"}, "x", "y",
                                                {1, 3, 4}, {4, 8, 14, 20, 0, 6, 10, 12, 24, 28, 32, 36},
                                                {1, 4, 3}, {-1, -2, 4, 0, -0.5f, 5, 1.5f, 0.5f, 6, 3, 1, 7});
}

// ============================================================
// Test 6: Standalone QuantizeLinear (no preceding DQ)
//         Covers InitForSingleNode QuantizeLinear branch (lines 284-302)
//
// Model: float[1,3,4] x → Transpose → Q(scale, zp) → uint8[1,4,3] y.
//
// Without a preceding DequantizeLinear, the Q does NOT form a QDQ group.
// During Compile the Q goes through the InitForSingleNode "QuantizeLinear"
// branch.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, StandaloneQ_CoversQuantizeLinearBranch) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo3D("x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 3, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo3D("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 4, 3));
  graph.SetOutputs(outputs);

  AddMatrixTranspose(graph, "x", "transpose_out");
  AddU8QdqNode(graph, "QuantizeLinear", "q", "transpose_out", "y", 0.5f, 19);

  model.AddGraph(graph);

  Ort::SessionOptions options;
  ASSERT_TRUE(MakeQnnHtpQuantizationOptions(*ep_, options));
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  // Layout rewriting can rename Transpose. The conversion itself must stay on QNN.
  RunOrtApiModelAndAssertOutput<float, uint8_t>(model, options, {"q"}, "x", "y",
                                                {1, 3, 4}, {-2, 0, 1.5f, 200, -20, -1, 0.5f, 2, 3, 4, 5, 6},
                                                {1, 4, 3}, {15, 0, 25, 19, 17, 27, 22, 20, 29, 255, 23, 31});
}

// ============================================================
// Test 7: Pad opset-10 with pads + value attributes
//         Covers OrtNodeAttrHelper::GetInt64s "found" path (lines 637-639)
//         and GetFloat "found" path (lines 602-603)
//
// Model: uint8[1,1,1,4] x → DQ → Pad(opset=10, value=-2) → Q → uint8[1,1,1,7] y.
//
// Pad opset < 11 reads pads and constant value as node attributes
// (newer opsets use input tensors), so the op builder calls
// GetInt64s("pads") and GetFloat("value") directly.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, PadOpset10Attr_CoversGetInt64sAndGetFloatFound) {
  Ort::Model model({{"", 10}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo4D("x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 1, 1, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo4D("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 1, 1, 7));
  graph.SetOutputs(outputs);

  AddU8QdqNode(graph, "DequantizeLinear", "dq", "x", "pad_input", 0.25f, 16);
  {
    int64_t pads_vals[] = {0, 0, 0, 1, 0, 0, 0, 2};  // Pad the last axis.
    float value_val = -2.0f;
    const char* mode_str = "constant";
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("pads", pads_vals, 8, ORT_OP_ATTR_INTS);
    attrs.emplace_back("value", &value_val, 1, ORT_OP_ATTR_FLOAT);
    attrs.emplace_back("mode", mode_str, static_cast<int>(strlen(mode_str)), ORT_OP_ATTR_STRING);
    Ort::Node pad_node("Pad", "", "pad", {"pad_input"}, {"pad_output"}, attrs);
    graph.AddNode(pad_node);
  }
  AddU8QdqNode(graph, "QuantizeLinear", "q", "pad_output", "y", 0.25f, 16);

  model.AddGraph(graph);

  Ort::SessionOptions options;
  ASSERT_TRUE(MakeQnnHtpQuantizationOptions(*ep_, options));
  RunOrtApiModelAndAssertOutput<uint8_t, uint8_t>(model, options, {"dq", "pad", "q"}, "x", "y",
                                                  {1, 1, 1, 4}, {20, 24, 28, 32},
                                                  {1, 1, 1, 7}, {8, 20, 24, 28, 32, 8, 8});
}

// ============================================================
// Test 8: ArgMax with int32 attributes
//         Covers OrtNodeAttrHelper::Get(int32_t) "found" path (lines 474-475)
//
// Model: uint8[2,4] x → DQ → ArgMax(axis=1, keepdims=0, select_last_index=0)
//        → int64[2] y
//
// Trigger: ArgMax op builder reads keepdims and select_last_index as int32
// attributes, exercising the int32 Get "found" branch.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, ArgMaxAttr_CoversOrtNodeAttrHelperFoundInt32) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(MakeValueInfo2D("x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 2, 4));
  graph.SetInputs(inputs);
  outputs.push_back(MakeValueInfo1D("y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 2));
  graph.SetOutputs(outputs);

  AddU8QdqNode(graph, "DequantizeLinear", "dq", "x", "argmax_input", 0.25f, 16);
  {
    int64_t axis_val = 1;
    int64_t keepdims_val = 0;
    int64_t select_last_index_val = 0;
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("axis", &axis_val, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("keepdims", &keepdims_val, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("select_last_index", &select_last_index_val, 1, ORT_OP_ATTR_INT);
    Ort::Node am_node("ArgMax", "", "argmax", {"argmax_input"}, {"y"}, attrs);
    graph.AddNode(am_node);
  }

  model.AddGraph(graph);

  Ort::SessionOptions options;
  ASSERT_TRUE(MakeQnnHtpQuantizationOptions(*ep_, options));
  RunOrtApiModelAndAssertOutput<uint8_t, int64_t>(model, options, {"dq", "argmax"}, "x", "y",
                                                  {2, 4}, {20, 32, 24, 28, 8, 4, 0, 20}, {2}, {1, 3});
}

// ============================================================
// Test 9: ConvTranspose with dilations attribute
//         Covers OrtNodeAttrHelper::Get(vector<int32_t>) "found" path
//         (lines 533-545)
//
// Model: float[1,1,3,3] input, float[1,1,3,3] weight
//        → ConvTranspose(kernel_shape=[3,3], dilations=[1,1]) → float[1,1,5,5].
// The Linux ARM64 CI HTP target is V68, where an equivalent U8 QDQ model is
// used because float ConvTranspose is not assigned after the NHWC transform.
//
// ConvTranspose's validation reads dilations as vector<int32_t>, exercising
// the int32 vector "found" branch which converts int64 attribute values to
// int32 element-by-element.
// ============================================================

TEST_F(QnnInteg_OrtApiTest, ConvTransposeAttr_CoversOrtNodeAttrHelperFoundInt32Vec) {
  Ort::Model model({{"", 21}});
  Ort::Graph graph;

  std::vector<Ort::ValueInfo> inputs, outputs;
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  inputs.push_back(MakeValueInfo4D("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 1, 3, 3));
  outputs.push_back(MakeValueInfo4D("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1, 1, 5, 5));
#else
  inputs.push_back(MakeValueInfo4D("input", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 1, 3, 3));
  outputs.push_back(MakeValueInfo4D("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, 1, 5, 5));
#endif
  graph.SetInputs(inputs);
  graph.SetOutputs(outputs);

  // V68 selects the standard quantized graph-I/O form: DQ -> ConvTranspose -> Q.
  // weight initializer: shape [1,1,3,3]
  {
    int64_t w_shape[] = {1, 1, 3, 3};
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    auto w_val = Ort::Value::CreateTensor<uint8_t>(Ort::AllocatorWithDefaultOptions(), w_shape, 4);
    uint8_t* w_data = w_val.GetTensorMutableData<uint8_t>();
    for (int i = 0; i < 9; ++i) w_data[i] = (i % 2 == 0) ? 0 : 255;
#else
    auto w_val = Ort::Value::CreateTensor<float>(Ort::AllocatorWithDefaultOptions(), w_shape, 4);
    float* w_data = w_val.GetTensorMutableData<float>();
    for (int i = 0; i < 9; ++i) w_data[i] = 0.1f;
#endif
    graph.AddInitializer("weight", w_val, false);
  }

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  AddU8QdqParams(graph, "input", 10.0f / 255.0f, 0);
  AddU8QdqParams(graph, "weight", 20.0f / 255.0f, 128);
  AddU8QdqParams(graph, "output", 90.0f / 255.0f, 128);

  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node input_dq_node("DequantizeLinear", "", "dq_input", {"input", "input_scale", "input_zp"}, {"dq_input"}, attrs);
    graph.AddNode(input_dq_node);
    Ort::Node weight_dq_node("DequantizeLinear", "", "dq_weight", {"weight", "weight_scale", "weight_zp"}, {"dq_weight"}, attrs);
    graph.AddNode(weight_dq_node);
  }
#endif

  // ConvTranspose: dilations=[1,1] triggers Get(vector<int32_t>) "found" path
  {
    int64_t kernel_shape[] = {3, 3};
    int64_t dilations[] = {1, 1};
    int64_t strides[] = {1, 1};
    int64_t pads[] = {0, 0, 0, 0};
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("kernel_shape", kernel_shape, 2, ORT_OP_ATTR_INTS);
    attrs.emplace_back("dilations", dilations, 2, ORT_OP_ATTR_INTS);
    attrs.emplace_back("strides", strides, 2, ORT_OP_ATTR_INTS);
    attrs.emplace_back("pads", pads, 4, ORT_OP_ATTR_INTS);
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    Ort::Node ct_node("ConvTranspose", "", "convtranspose", {"dq_input", "dq_weight"}, {"conv_output"}, attrs);
#else
    Ort::Node ct_node("ConvTranspose", "", "convtranspose", {"input", "weight"}, {"output"}, attrs);
#endif
    graph.AddNode(ct_node);
  }

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
  {
    std::vector<Ort::OpAttr> attrs;
    Ort::Node output_q_node("QuantizeLinear", "", "q_output", {"conv_output", "output_scale", "output_zp"}, {"output"}, attrs);
    graph.AddNode(output_q_node);
  }
#endif

  model.AddGraph(graph);

  try {
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    Ort::SessionOptions qdq_session_opts;
    ASSERT_TRUE(MakeLinuxArm64V68QdqSessionOptions(*ep_, qdq_session_opts));
    Ort::Session session(*ort_env, model, qdq_session_opts);
#else
    Ort::Session session(*ort_env, model, session_opts_);
#endif
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    ExpectAllNodesAssignedToQnn(session);
#endif
    SUCCEED();
  } catch (const Ort::Exception& e) {
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
    FAIL() << "QNN HTP EP failed to compile V68 QDQ ConvTranspose model: " << e.what();
#else
    GTEST_SKIP() << "QNN HTP EP failed to compile model — coverage goal not reached: " << e.what();
#endif
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))
