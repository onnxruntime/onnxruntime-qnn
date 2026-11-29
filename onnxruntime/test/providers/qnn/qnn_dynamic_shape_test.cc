// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Dynamic-input-shape integration tests (public API only): static and shape-specialized JIT,
// AOT contract export/restore, preparation paths and fatal-initialization propagation.
// NonZero is covered only as an opt-in padded graph output.

#if !defined(ORT_MINIMAL_BUILD)

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"
#include "test/providers/qnn/qnn_test_utils.h"

// in test_main.cc
extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

namespace {

constexpr const char* kShapeContractAttr = "qnn_shape_contract";

void SetTensorType(ONNX_NAMESPACE::ValueInfoProto* value_info, const std::string& name, int32_t elem_type,
                   const std::vector<int64_t>& dims, const std::vector<std::string>& symbols = {}) {
  value_info->set_name(name);
  auto* tensor_type = value_info->mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(elem_type);
  auto* shape = tensor_type->mutable_shape();
  for (size_t i = 0; i < dims.size(); ++i) {
    auto* dim = shape->add_dim();
    if (dims[i] >= 0) {
      dim->set_dim_value(dims[i]);
    } else if (i < symbols.size() && !symbols[i].empty()) {
      dim->set_dim_param(symbols[i]);
    }
  }
}

// X [N,3,4] -> Transpose(0,2,1) -> Reshape([0,-1]) -> Identity -> Y [N,12]
// With add_unsupported, Y2 = Hardmax(R) is placed on CPU (partial QNN claim).
std::string BuildChainModel(int64_t batch, bool add_unsupported = false) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  auto* graph = model.mutable_graph();
  graph->set_name("dynamic_shape_chain");

  const std::string batch_symbol = batch < 0 ? "N" : "";
  SetTensorType(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {batch, 3, 4},
                {batch_symbol, "", ""});
  SetTensorType(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {batch, 12},
                {batch_symbol, ""});

  auto* shape_init = graph->add_initializer();
  shape_init->set_name("target_shape");
  shape_init->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  shape_init->add_dims(2);
  shape_init->add_int64_data(0);
  shape_init->add_int64_data(-1);

  auto* transpose = graph->add_node();
  transpose->set_op_type("Transpose");
  transpose->set_name("transpose");
  transpose->add_input("X");
  transpose->add_output("T");
  auto* perm = transpose->add_attribute();
  perm->set_name("perm");
  perm->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INTS);
  for (int64_t p : {0, 2, 1}) {
    perm->add_ints(p);
  }

  auto* reshape = graph->add_node();
  reshape->set_op_type("Reshape");
  reshape->set_name("reshape");
  reshape->add_input("T");
  reshape->add_input("target_shape");
  reshape->add_output("R");

  auto* identity = graph->add_node();
  identity->set_op_type("Identity");
  identity->set_name("identity");
  identity->add_input("R");
  identity->add_output("Y");

  if (add_unsupported) {
    SetTensorType(graph->add_output(), "Y2", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {batch, 12},
                  {batch_symbol, ""});
    auto* hardmax = graph->add_node();
    hardmax->set_op_type("Hardmax");
    hardmax->set_name("hardmax_cpu");
    hardmax->add_input("R");
    hardmax->add_output("Y2");
  }

  std::string data;
  model.SerializeToString(&data);
  return data;
}

// Standard inference resolves the originally unknown output shape from an immutable initializer.
// This model needs no EP-local control-value propagation rule.
std::string BuildInferredReshapeModel() {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  model.add_opset_import()->set_version(11);
  auto* graph = model.mutable_graph();
  graph->set_name("inferred_reshape");
  SetTensorType(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {6});
  SetTensorType(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {-1, -1});
  auto* init = graph->add_initializer();
  init->set_name("target_shape");
  init->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  init->add_dims(2);
  init->add_int64_data(2);
  init->add_int64_data(3);
  auto* reshape = graph->add_node();
  reshape->set_name("reshape");
  reshape->set_op_type("Reshape");
  reshape->add_input("X");
  reshape->add_input("target_shape");
  reshape->add_output("Y");
  std::string data;
  model.SerializeToString(&data);
  return data;
}

// X -> Q -> DQ -> Transpose(0,2,1) -> Q -> DQ -> Y [N,4,3]; uint8 with scale 1 keeps 0..15 exact.
std::string BuildQdqTransposeModel(int64_t batch) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  auto* graph = model.mutable_graph();
  graph->set_name("dynamic_shape_qdq_transpose");
  SetTensorType(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {batch, 3, 4});
  SetTensorType(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {batch, 4, 3});

  auto* scale = graph->add_initializer();
  scale->set_name("scale");
  scale->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  scale->add_float_data(1.0f);
  auto* zero_point = graph->add_initializer();
  zero_point->set_name("zero_point");
  zero_point->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  zero_point->add_int32_data(0);

  auto add_node = [&](const char* op, const char* name, std::vector<std::string> inputs, const char* output) {
    auto* node = graph->add_node();
    node->set_op_type(op);
    node->set_name(name);
    for (const std::string& in : inputs) {
      node->add_input(in);
    }
    node->add_output(output);
    return node;
  };
  add_node("QuantizeLinear", "q_in", {"X", "scale", "zero_point"}, "x_q");
  add_node("DequantizeLinear", "dq_in", {"x_q", "scale", "zero_point"}, "x_dq");
  auto* transpose = add_node("Transpose", "transpose", {"x_dq"}, "t");
  auto* perm = transpose->add_attribute();
  perm->set_name("perm");
  perm->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INTS);
  for (int64_t p : {0, 2, 1}) {
    perm->add_ints(p);
  }
  add_node("QuantizeLinear", "q_out", {"t", "scale", "zero_point"}, "t_q");
  add_node("DequantizeLinear", "dq_out", {"t_q", "scale", "zero_point"}, "Y");

  std::string data;
  model.SerializeToString(&data);
  return data;
}

std::string RenameTensors(const std::string& model_data, const std::string& suffix) {
  ONNX_NAMESPACE::ModelProto model;
  EXPECT_TRUE(model.ParseFromString(model_data));
  auto* graph = model.mutable_graph();
  for (auto& vi : *graph->mutable_input()) {
    vi.set_name(vi.name() + suffix);
  }
  for (auto& vi : *graph->mutable_output()) {
    vi.set_name(vi.name() + suffix);
  }
  for (auto& init : *graph->mutable_initializer()) {
    init.set_name(init.name() + suffix);
  }
  for (auto& node : *graph->mutable_node()) {
    node.set_name(node.name() + suffix);
    for (auto& in : *node.mutable_input()) {
      in += suffix;
    }
    for (auto& out : *node.mutable_output()) {
      out += suffix;
    }
  }
  std::string data;
  model.SerializeToString(&data);
  return data;
}

ProviderOptions HtpOptions(bool single_prepare_thread = true) {
  ProviderOptions options;
  options["backend_type"] = "htp";
  options["offload_graph_io_quantization"] = "0";
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  if (single_prepare_thread) {
    options["num_graph_prepare_threads"] = "1";
  }
#else
  (void)single_prepare_thread;
#endif
  return options;
}

std::vector<float> MakeInput(int64_t batch, float offset) {
  std::vector<float> data(static_cast<size_t>(batch * 12));
  for (size_t i = 0; i < data.size(); ++i) {
    // Small integers are exact in fp16.
    data[i] = static_cast<float>((static_cast<int64_t>(i) + static_cast<int64_t>(offset)) % 16);
  }
  return data;
}

// Reference: Y[n, k*3+i] = X[n, i, k].
std::vector<float> Reference(const std::vector<float>& x, int64_t batch) {
  std::vector<float> y(x.size());
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t i = 0; i < 3; ++i) {
      for (int64_t k = 0; k < 4; ++k) {
        y[static_cast<size_t>(n * 12 + k * 3 + i)] = x[static_cast<size_t>(n * 12 + i * 4 + k)];
      }
    }
  }
  return y;
}

// Runs X with the given shape and returns Y. Throws on ORT/EP rejection.
std::vector<float> RunChain(Ort::Session& session, std::vector<float> input, const std::vector<int64_t>& shape,
                            std::vector<int64_t>* output_shape = nullptr, const std::string& name_suffix = "") {
  Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value x = Ort::Value::CreateTensor<float>(info, input.data(), input.size(), shape.data(), shape.size());
  const std::string input_name = "X" + name_suffix;
  const std::string output_name = "Y" + name_suffix;
  const char* input_names[] = {input_name.c_str()};
  const char* output_names[] = {output_name.c_str()};
  std::vector<Ort::Value> outputs = session.Run(Ort::RunOptions{}, input_names, &x, 1, output_names, 1);
  auto type_shape = outputs[0].GetTensorTypeAndShapeInfo();
  if (output_shape != nullptr) {
    *output_shape = type_shape.GetShape();
  }
  const float* data = outputs[0].GetTensorData<float>();
  return std::vector<float>(data, data + type_shape.GetElementCount());
}

void ExpectChainRuns(Ort::Session& session, int64_t batch, std::vector<int64_t> expected_shape = {},
                     const std::string& name_suffix = "") {
  if (expected_shape.empty()) {
    expected_shape = {batch, 12};
  }
  for (float offset : {0.0f, 5.0f}) {  // Different data with the same input shape.
    const std::vector<float> x = MakeInput(batch, offset);
    std::vector<int64_t> y_shape;
    const std::vector<float> y = RunChain(session, x, {batch, 3, 4}, &y_shape, name_suffix);
    EXPECT_EQ(y_shape, expected_shape);
    const std::vector<float> expected = Reference(x, batch);
    ASSERT_EQ(y.size(), expected.size());
    for (size_t i = 0; i < y.size(); ++i) {
      // HTP may run float graphs at reduced precision; data movement must still be exact to ~1e-4.
      EXPECT_NEAR(y[i], expected[i], 1e-4f * (1.0f + expected[i])) << "index " << i;
    }
  }
}

void ExpectInferredReshapeRuns(Ort::Session& session) {
  for (float offset : {-3.0f, 5.0f}) {
    const std::vector<float> input{offset, offset + 1, offset + 2, offset + 3, offset + 4, offset + 5};
    std::vector<int64_t> shape;
    EXPECT_THAT(RunChain(session, input, {6}, &shape), testing::Pointwise(testing::FloatEq(), input));
    EXPECT_EQ(shape, std::vector<int64_t>({2, 3}));
  }
}

// X float [2,3] -> NonZero -> Y int64 [2,-1] (dynamic declaration, as in source models).
std::string BuildNonZeroModel(int64_t first_dim = 2, bool constant_input = false) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);
  auto* graph = model.mutable_graph();
  graph->set_name("dynamic_shape_padded_nonzero");
  if (constant_input) {
    auto* input = graph->add_initializer();
    input->set_name("X");
    input->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    input->add_dims(2);
    input->add_dims(3);
    for (float value : {1.0f, 0.0f, 3.0f, 0.0f, 5.0f, 0.0f}) {
      input->add_float_data(value);
    }
  } else {
    SetTensorType(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {first_dim, 3},
                  {first_dim < 0 ? "N" : "", ""});
  }
  SetTensorType(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_INT64, {2, -1});
  auto* nonzero = graph->add_node();
  nonzero->set_op_type("NonZero");
  nonzero->set_name("nonzero");
  nonzero->add_input("X");
  nonzero->add_output("Y");
  std::string data;
  model.SerializeToString(&data);
  return data;
}

// Same-S data with C = 0, 3 and 6: the output keeps capacity P = 6, valid indices first, -1 after.
void ExpectPaddedNonZeroRuns(Ort::Session& session, bool check_wrong_shape = false) {
  const std::vector<std::vector<float>> inputs = {
      {0, 0, 0, 0, 0, 0}, {1, 0, 3, 0, 5, 0}, {1, 1, 1, 1, 1, 1}};
  Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  const std::vector<int64_t> x_shape = {2, 3};
  if (check_wrong_shape) {
    std::vector<float> x(6, 1.0f);
    const std::vector<int64_t> wrong_shape = {3, 2};
    Ort::Value input = Ort::Value::CreateTensor<float>(info, x.data(), x.size(), wrong_shape.data(), wrong_shape.size());
    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    EXPECT_THROW(session.Run(Ort::RunOptions{}, input_names, &input, 1, output_names, 1), Ort::Exception);
  }
  for (std::vector<float> x : inputs) {
    std::vector<int64_t> expected(12, -1);
    int64_t c = 0;
    for (int64_t i = 0; i < 6; ++i) {
      if (x[static_cast<size_t>(i)] != 0) {
        expected[static_cast<size_t>(c)] = i / 3;
        expected[static_cast<size_t>(6 + c)] = i % 3;
        ++c;
      }
    }
    Ort::Value input = Ort::Value::CreateTensor<float>(info, x.data(), x.size(), x_shape.data(), x_shape.size());
    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    std::vector<Ort::Value> outputs = session.Run(Ort::RunOptions{}, input_names, &input, 1, output_names, 1);
    EXPECT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), std::vector<int64_t>({2, 6}));
    const int64_t* y = outputs[0].GetTensorData<int64_t>();
    EXPECT_EQ(std::vector<int64_t>(y, y + 12), expected) << "C = " << c;
  }
}

ONNX_NAMESPACE::ModelProto LoadModel(const std::string& path) {
  ONNX_NAMESPACE::ModelProto model;
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  EXPECT_TRUE(ifs.good()) << path;
  EXPECT_TRUE(model.ParseFromIstream(&ifs)) << path;
  return model;
}

ONNX_NAMESPACE::AttributeProto* FindContractAttr(ONNX_NAMESPACE::ModelProto& model) {
  for (auto& node : *model.mutable_graph()->mutable_node()) {
    if (node.op_type() != "EPContext") {
      continue;
    }
    for (auto& attr : *node.mutable_attribute()) {
      if (attr.name() == kShapeContractAttr) {
        return &attr;
      }
    }
  }
  return nullptr;
}

// An unrelated unknown-rank input must not force static QNN partitions onto the contract path.
std::string BuildModelWithUnusedInput(const std::string& model_data = BuildChainModel(2)) {
  ONNX_NAMESPACE::ModelProto model;
  EXPECT_TRUE(model.ParseFromString(model_data));
  auto* input = model.mutable_graph()->add_input();
  input->set_name("unused");
  input->mutable_type()->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  std::string data;
  model.SerializeToString(&data);
  return data;
}

void ExpectExplicitShapeContract(ONNX_NAMESPACE::ModelProto& model) {
  const auto* attr = FindContractAttr(model);
  ASSERT_NE(attr, nullptr);
  ASSERT_FALSE(attr->s().empty());
  const auto contract = nlohmann::json::parse(attr->s());
  EXPECT_EQ(contract.at("schema"), "qnn.shape_contract");
  EXPECT_EQ(contract.at("version"), 1);
  EXPECT_EQ(contract.at("backend"), "htp");
  ASSERT_FALSE(contract.at("signature").empty());
  EXPECT_EQ(contract.at("signature").at(0).at("name"), "X");
  EXPECT_EQ(contract.at("signature").at(0).at("dims"), nlohmann::json({2, 3, 4}));
  ASSERT_EQ(contract.at("inputs").size(), 1u);
  ASSERT_EQ(contract.at("outputs").size(), 1u);
  ASSERT_EQ(contract.at("physical").size(), 2u);
  EXPECT_EQ(contract.at("inputs").at(0).at("name"), "X");
  EXPECT_EQ(contract.at("outputs").at(0).at("name"), "Y");
  EXPECT_EQ(contract.at("physical").at(0).at("dims"), nlohmann::json({2, 3, 4}));
  EXPECT_EQ(contract.at("physical").at(1).at("dims"), nlohmann::json({2, 12}));
  auto node = std::find_if(model.graph().node().begin(), model.graph().node().end(), [](const auto& value) {
    return value.op_type() == "EPContext";
  });
  ASSERT_NE(node, model.graph().node().end());
  EXPECT_EQ(contract.at("graph"), node->name());
}

// Models generated on the static path have no contract. Supply explicit versioned metadata to
// exercise restore/validation independently of native inference; these fixtures use float32 I/O.
void AddExactShapeContract(ONNX_NAMESPACE::ModelProto& model) {
  auto dims = [](const ONNX_NAMESPACE::ValueInfoProto& value) {
    std::vector<int64_t> result;
    for (const auto& dim : value.type().tensor_type().shape().dim()) {
      EXPECT_TRUE(dim.has_dim_value());
      result.push_back(dim.dim_value());
    }
    return result;
  };
  for (auto& node : *model.mutable_graph()->mutable_node()) {
    if (node.op_type() != "EPContext") {
      continue;
    }
    nlohmann::json contract{{"schema", "qnn.shape_contract"}, {"version", 1}, {"graph", node.name()}, {"backend", "htp"}};
    for (const char* key : {"signature", "inputs", "outputs", "physical"}) {
      contract[key] = nlohmann::json::array();
    }
    for (const auto& input : model.graph().input()) {
      const auto shape = dims(input);
      contract["signature"].push_back({{"name", input.name()}, {"dtype", input.type().tensor_type().elem_type()}, {"dims", shape}, {"symbols", std::vector<std::string>(shape.size())}});
      if (!input.type().tensor_type().has_shape()) {
        contract["signature"].back()["rank_known"] = false;
      }
    }
    for (bool is_input : {true, false}) {
      const auto& names = is_input ? node.input() : node.output();
      const auto& values = is_input ? model.graph().input() : model.graph().output();
      for (int i = 0; i < names.size(); ++i) {
        auto value = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.name() == names.Get(i); });
        ASSERT_NE(value, values.end());
        const auto shape = dims(*value);
        nlohmann::json logical_dims = nlohmann::json::array();
        for (int64_t dim : shape) {
          logical_dims.push_back({{"k", "x"}, {"v", dim}});
        }
        contract[is_input ? "inputs" : "outputs"].push_back(
            {{"name", value->name()}, {"index", i}, {"dtype", value->type().tensor_type().elem_type()}, {"dims", logical_dims}});
        contract["physical"].push_back({{"name", value->name()}, {"input", is_input}, {"qnn_dtype", static_cast<int32_t>(QNN_DATATYPE_FLOAT_32)}, {"dims", shape}});
      }
    }
    auto* attr = node.add_attribute();
    attr->set_name(kShapeContractAttr);
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
    attr->set_s(contract.dump());
  }
}

// Generates an embedded-mode EPContext model and returns its path.
std::string GenerateContextModel(const std::string& model_data, const std::string& ctx_path,
                                 bool prepare_only = false, int64_t symbolic_override = -1,
                                 bool disable_optimizations = false) {
  std::remove(ctx_path.c_str());
  Ort::SessionOptions so;
  if (disable_optimizations) {
    so.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  }
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
  so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
  so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
  if (prepare_only) {
    so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_only", "1");
  }
  if (symbolic_override > 0) {
    so.AddFreeDimensionOverrideByName("N", symbolic_override);
  }
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model_data.data(), model_data.size(), so));
  EXPECT_TRUE(std::filesystem::exists(ctx_path));
  return ctx_path;
}

std::string Serialize(const ONNX_NAMESPACE::ModelProto& model) {
  std::string data;
  model.SerializeToString(&data);
  return data;
}

void ExpectSessionCreationFails(const std::string& model_data, bool disable_cpu_fallback,
                                const std::string& expected_substr) {
  Ort::SessionOptions so;
  if (disable_cpu_fallback) {
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  }
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  try {
    Ort::Session session(*ort_env, model_data.data(), model_data.size(), so);
    ADD_FAILURE() << "Session creation unexpectedly succeeded; expected: " << expected_substr;
  } catch (const Ort::Exception& e) {
    EXPECT_THAT(e.what(), testing::HasSubstr(expected_substr));
  }
}

}  // namespace

// Exact-static JIT: full QNN claim (fallback disabled), repeated Runs with matching input shapes.
TEST_F(QnnHTPBackendTests, DynamicShape_ExactStatic_Jit) {
  const std::string model = BuildChainModel(2);
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  ExpectChainRuns(scoped.session(), 2);

  // Same bytes, different external shape or dtype: rejected, then the next matching Run succeeds.
  EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
  {
    std::vector<int32_t> same_bytes(24, 1);
    const std::vector<int64_t> shape = {2, 3, 4};
    Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Ort::Value x = Ort::Value::CreateTensor<int32_t>(info, same_bytes.data(), same_bytes.size(), shape.data(),
                                                     shape.size());
    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    EXPECT_THROW(scoped.session().Run(Ort::RunOptions{}, input_names, &x, 1, output_names, 1), Ort::Exception);
  }
  ExpectChainRuns(scoped.session(), 2);
}

// Symbolic graph input specialized through the existing named-dimension override.
TEST_F(QnnHTPBackendTests, DynamicShape_SymbolicOverride_Jit) {
  const std::string model = BuildChainModel(-1);
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  so.AddFreeDimensionOverrideByName("N", 2);
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  ExpectChainRuns(scoped.session(), 2);

  // A different input shape is rejected without recompilation.
  EXPECT_THROW(RunChain(scoped.session(), MakeInput(3, 0), {3, 3, 4}), Ort::Exception);
  ExpectChainRuns(scoped.session(), 2);
}

// Static AOT omits the contract; an explicit contract is still validated on the same artifact.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_StaticAndContractLoad) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_aot_ctx.onnx");
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
  for (bool with_contract : {false, true}) {
    if (with_contract) {
      ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(ctx_model));
    }
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    const std::string ctx_data = Serialize(ctx_model);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
    ExpectChainRuns(scoped.session(), 2);
    EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
    ExpectChainRuns(scoped.session(), 2);
  }
  std::remove(ctx_path.c_str());
}

TEST_F(QnnHTPBackendTests, DynamicShape_UnusedInput_ExplicitContractLoad) {
  for (bool prepare_only : {false, true}) {
    SCOPED_TRACE(prepare_only);
    const std::string ctx_path = GenerateContextModel(BuildModelWithUnusedInput(),
                                                      "./qnn_dynamic_shape_native_contract_ctx.onnx", prepare_only);
    auto ctx_model = LoadModel(ctx_path);
    std::remove(ctx_path.c_str());
    ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
    ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(ctx_model));
    ASSERT_NO_FATAL_FAILURE(ExpectExplicitShapeContract(ctx_model));
    // Weak output declarations ensure the restored contract determines the actual allocation.
    auto* shape = ctx_model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->mutable_shape();
    ASSERT_EQ(shape->dim_size(), 2);
    for (auto& dim : *shape->mutable_dim()) {
      dim.clear_dim_value();
    }
    {
      Ort::SessionOptions so;
      so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
      RegisteredEpDeviceUniquePtr ep;
      RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
      const auto data = Serialize(ctx_model);
      ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, data.data(), data.size(), so));
      EXPECT_EQ(scoped.session().GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
                std::vector<int64_t>({-1, -1}));
      ExpectChainRuns(scoped.session(), 2);
      EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
      ExpectChainRuns(scoped.session(), 2);
    }
    ctx_model.mutable_graph()->mutable_input(0)->mutable_type()->mutable_tensor_type()->mutable_shape()->mutable_dim(0)->set_dim_value(3);
    ExpectSessionCreationFails(Serialize(ctx_model), true, "compiled signature requires 2");
  }
}

TEST_F(QnnHTPBackendTests, DynamicShape_InferredExactOutput_JitAot) {
  const std::string model = BuildInferredReshapeModel();
  {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    ExpectInferredReshapeRuns(scoped.session());
  }
  const std::string ctx_path = GenerateContextModel(model, "./qnn_dynamic_shape_inferred_ctx.onnx", false, -1, true);
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  std::remove(ctx_path.c_str());
  ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
  ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(ctx_model));
  ASSERT_EQ(ctx_model.graph().output_size(), 1);
  auto* wrapper_shape = ctx_model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->mutable_shape();
  ASSERT_EQ(wrapper_shape->dim_size(), 2);
  EXPECT_EQ(wrapper_shape->dim(0).dim_value(), 2);
  EXPECT_EQ(wrapper_shape->dim(1).dim_value(), 3);
  // Loading weaker wrapper declarations must still allocate from the restored exact contract.
  wrapper_shape->mutable_dim(0)->clear_dim_value();
  wrapper_shape->mutable_dim(1)->clear_dim_value();

  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  const std::string ctx_data = Serialize(ctx_model);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
  EXPECT_EQ(scoped.session().GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
            std::vector<int64_t>({-1, -1}));
  ExpectInferredReshapeRuns(scoped.session());
}

// AOT wrapper inputs retain specialized numeric shapes, so loading needs no dimension override.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_SymbolicOverride) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(-1), "./qnn_dynamic_shape_aot_sym_ctx.onnx",
                                                    /*prepare_only=*/false, /*symbolic_override=*/2);
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  std::remove(ctx_path.c_str());
  ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
  const auto& x_dim0 = ctx_model.graph().input(0).type().tensor_type().shape().dim(0);
  EXPECT_TRUE(x_dim0.has_dim_value());
  EXPECT_EQ(x_dim0.dim_value(), 2);

  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  const std::string ctx_data = Serialize(ctx_model);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
  ExpectChainRuns(scoped.session(), 2);
  EXPECT_THROW(RunChain(scoped.session(), MakeInput(3, 0), {3, 3, 4}), Ort::Exception);
}

// A wrapper whose effective inputs no longer declare compiled shapes fails initialization; Session
// validation would otherwise accept a different external shape.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_WrapperSignatureMismatchRejected) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_aot_sig_ctx.onnx");
  ONNX_NAMESPACE::ModelProto original = LoadModel(ctx_path);
  ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(original));
  std::remove(ctx_path.c_str());

  auto with_x_dim0 = [&](const std::function<void(ONNX_NAMESPACE::TensorShapeProto_Dimension&)>& mutate) {
    ONNX_NAMESPACE::ModelProto model = original;
    mutate(*model.mutable_graph()->mutable_input(0)->mutable_type()->mutable_tensor_type()->mutable_shape()->mutable_dim(0));
    return Serialize(model);
  };
  const std::string symbolic = with_x_dim0([](auto& dim) { dim.set_dim_param("N"); });
  const std::string different = with_x_dim0([](auto& dim) { dim.set_dim_value(3); });

  for (bool disable_fallback : {false, true}) {
    ExpectSessionCreationFails(symbolic, disable_fallback, "apply the same free-dimension override");
    ExpectSessionCreationFails(different, disable_fallback, "compiled signature requires 2");
  }
  {
    // Same symbol, wrong override value.
    Ort::SessionOptions so;
    so.AddFreeDimensionOverrideByName("N", 3);
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    EXPECT_THROW(Ort::Session(*ort_env, symbolic.data(), symbolic.size(), so), Ort::Exception);
  }
  {
    // The override matching the compiled shape restores the contract.
    Ort::SessionOptions so;
    so.AddFreeDimensionOverrideByName("N", 2);
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, symbolic.data(), symbolic.size(), so));
    ExpectChainRuns(scoped.session(), 2);
  }
}

// Malformed, unknown-version and mismatched contracts fail closed; an absent contract uses the
// exact-static legacy policy.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_InvalidContractsRejectedDuringInitialization) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_aot_bad_ctx.onnx");
  ONNX_NAMESPACE::ModelProto original = LoadModel(ctx_path);
  ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(original));
  std::remove(ctx_path.c_str());

  auto with_contract = [&](const std::function<void(std::string&)>& mutate) {
    ONNX_NAMESPACE::ModelProto model = original;
    ONNX_NAMESPACE::AttributeProto* attr = FindContractAttr(model);
    EXPECT_NE(attr, nullptr);
    std::string text = attr->s();
    mutate(text);
    attr->set_s(text);
    return Serialize(model);
  };

  for (bool disable_fallback : {false, true}) {
    ExpectSessionCreationFails(with_contract([](std::string& s) { s.clear(); }), disable_fallback,
                               "empty shape contract");
    ExpectSessionCreationFails(with_contract([](std::string& s) { s = "{not json"; }), disable_fallback,
                               "[shape artifact]");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 s.replace(s.find("\"version\":1"), 11, "\"version\":99");
                               }),
                               disable_fallback, "unsupported shape contract version");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 s.replace(s.find("\"graph\":\""), 9, "\"graph\":\"other_");
                               }),
                               disable_fallback, "contract belongs to graph");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 nlohmann::json encoded = nlohmann::json::parse(s);
                                 encoded["backend"] = "gpu";
                                 s = encoded.dump();
                               }),
                               disable_fallback, "contract was generated for backend gpu");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 s.replace(s.find("\"x\",\"v\":3"), 9, "\"x\",\"v\":5");
                               }),
                               disable_fallback, "does not match wrapper");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 const size_t begin = s.find("\"physical\":[");
                                 s.replace(begin, s.find("],\"schema\"", begin) + 1 - begin, "\"physical\":[]");
                               }),
                               disable_fallback, "no physical bindings to verify");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 nlohmann::json encoded = nlohmann::json::parse(s);
                                 auto& dim = encoded["physical"][0]["dims"][0];
                                 dim = dim.get<uint64_t>() + (uint64_t{1} << 32);
                                 s = encoded.dump();
                               }),
                               disable_fallback, "malformed physical dimension");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 nlohmann::json encoded = nlohmann::json::parse(s);
                                 encoded["outputs"][0]["dims"][0]["v"] = uint64_t{1} << 32;
                                 s = encoded.dump();
                               }),
                               disable_fallback, "exceeds the QNN dimension range");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 nlohmann::json encoded = nlohmann::json::parse(s);
                                 auto& dtype = encoded["physical"][0]["qnn_dtype"];
                                 dtype = dtype.get<uint64_t>() + (uint64_t{1} << 32);
                                 s = encoded.dump();
                               }),
                               disable_fallback, "malformed physical binding");
  }

  // Legacy artifact without a contract still loads under the exact-static policy.
  ONNX_NAMESPACE::ModelProto legacy = original;
  for (auto& node : *legacy.mutable_graph()->mutable_node()) {
    auto* attrs = node.mutable_attribute();
    for (int i = attrs->size() - 1; i >= 0; --i) {
      if (attrs->Get(i).name() == kShapeContractAttr) {
        attrs->DeleteSubrange(i, 1);
      }
    }
  }
  ASSERT_EQ(FindContractAttr(legacy), nullptr);
  const std::string legacy_data = Serialize(legacy);
  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, legacy_data.data(), legacy_data.size(), so));
  ExpectChainRuns(scoped.session(), 2);
}

// Static prepare-only artifacts need no contract or runtime I/O setup before export.
TEST_F(QnnHTPBackendTests, DynamicShape_PrepareOnly_StaticWithoutContract) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_prepare_only_ctx.onnx",
                                                    /*prepare_only=*/true);
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  ASSERT_EQ(FindContractAttr(ctx_model), nullptr);

  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  const std::string ctx_data = Serialize(ctx_model);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
  ExpectChainRuns(scoped.session(), 2);
  std::remove(ctx_path.c_str());
}

// Core resolves the output before native compilation; in-session reload uses the static path.
TEST_F(QnnHTPBackendTests, DynamicShape_PrepareAndLoad_StaticWithoutContract) {
  for (bool persist : {false, true}) {
    const std::string ctx_path = "./qnn_dynamic_shape_prepare_and_load_ctx.onnx";
    std::remove(ctx_path.c_str());
    const std::string model = BuildInferredReshapeModel();
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
    if (persist) {
      so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
      so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
      so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    }
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    EXPECT_EQ(scoped.session().GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
              std::vector<int64_t>({2, 3}));
    ExpectInferredReshapeRuns(scoped.session());
    EXPECT_THROW(RunChain(scoped.session(), std::vector<float>(6, 1.0f), {2, 3}), Ort::Exception);
    if (persist) {
      ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
      ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
      const auto& wrapper_shape = ctx_model.graph().output(0).type().tensor_type().shape();
      ASSERT_EQ(wrapper_shape.dim_size(), 2);
      EXPECT_EQ(wrapper_shape.dim(0).dim_value(), 2);
      EXPECT_EQ(wrapper_shape.dim(1).dim_value(), 3);
      std::remove(ctx_path.c_str());
    }
  }
}

TEST_F(QnnHTPBackendTests, DynamicShape_PrepareAndLoad_UnusedInputStaticPath) {
  for (bool persist : {false, true}) {
    SCOPED_TRACE(persist);
    const std::string ctx_path = "./qnn_dynamic_shape_reload_contract_ctx.onnx";
    std::remove(ctx_path.c_str());
    const std::string model = BuildModelWithUnusedInput();
    QnnTestLogCapture capture;
    Ort::SessionOptions so;
    AttachQnnTestLogCapture(so, capture);
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
    if (persist) {
      so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
      so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
      so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    }
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    EXPECT_GT(capture.CountContaining("prepare_and_load mode: reloading compiled context"), 0u);
    ExpectChainRuns(scoped.session(), 2);
    EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
    ExpectChainRuns(scoped.session(), 2);
    if (persist) {
      auto ctx_model = LoadModel(ctx_path);
      ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
      std::remove(ctx_path.c_str());
    } else {
      EXPECT_FALSE(std::filesystem::exists(ctx_path));
    }
  }
}

// Static offloaded I/O keeps its name mappings through export and in-session reload.
TEST_F(QnnHTPBackendTests, DynamicShape_OffloadGraphIo_JitAotPrepareAndLoad) {
  ProviderOptions options = HtpOptions();
  options["offload_graph_io_quantization"] = "1";
  const std::vector<int64_t> y_shape = {2, 4, 3};
  auto run_session = [&](const std::string& data, Ort::SessionOptions& so) {
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, options);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, data.data(), data.size(), so));
    ExpectChainRuns(scoped.session(), 2, y_shape);
    EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
    ExpectChainRuns(scoped.session(), 2, y_shape);
  };

  const std::string ctx_path = "./qnn_dynamic_shape_offload_ctx.onnx";
  for (bool with_unused_input : {false, true}) {
    SCOPED_TRACE(with_unused_input);
    const std::string model = with_unused_input ? BuildModelWithUnusedInput(BuildQdqTransposeModel(2)) : BuildQdqTransposeModel(2);
    {
      Ort::SessionOptions so;
      run_session(model, so);
    }
    for (bool prepare_and_load : {false, true}) {
      SCOPED_TRACE(prepare_and_load);
      std::remove(ctx_path.c_str());
      Ort::SessionOptions so;
      so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
      so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
      so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
      if (prepare_and_load) {
        so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
      }
      run_session(model, so);
      ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
      std::string overrides;
      for (const auto& node : ctx_model.graph().node()) {
        for (const auto& attr : node.attribute()) {
          if (node.op_type() == "EPContext" && attr.name() == "io_name_overrides") {
            overrides = attr.s();
          }
        }
      }
      ASSERT_FALSE(overrides.empty());
      ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
      std::remove(ctx_path.c_str());
      Ort::SessionOptions load_so;
      run_session(Serialize(ctx_model), load_so);
    }
  }
}

// Opt-in padded NonZero: the dynamic [2,-1] graph output is published with capacity P = 6 in JIT,
// from a freshly loaded AOT artifact (the wrapper keeps [2,-1]; the contract holds P) and through
// prepare_and_load.
TEST_F(QnnHTPBackendTests, DynamicShape_PaddedNonZero_JitAotPrepareAndLoad) {
  const std::string model = BuildNonZeroModel();
  ProviderOptions padded = HtpOptions();
  padded["enable_padded_dynamic_outputs"] = "1";
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    ExpectPaddedNonZeroRuns(scoped.session());

    // A different S (same element count) is rejected without recompiling; the next matching Run works.
    std::vector<float> x(6, 1.0f);
    const std::vector<int64_t> wrong_shape = {3, 2};
    Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(info, x.data(), x.size(), wrong_shape.data(), wrong_shape.size());
    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    EXPECT_THROW(scoped.session().Run(Ort::RunOptions{}, input_names, &input, 1, output_names, 1), Ort::Exception);
    ExpectPaddedNonZeroRuns(scoped.session());
  }

  const std::string ctx_path = "./qnn_dynamic_shape_padded_nonzero_ctx.onnx";
  std::remove(ctx_path.c_str());
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
    so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  }
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  std::remove(ctx_path.c_str());
  ONNX_NAMESPACE::AttributeProto* contract = FindContractAttr(ctx_model);
  ASSERT_NE(contract, nullptr);
  const auto output = nlohmann::json::parse(contract->s()).at("outputs").at(0);
  EXPECT_EQ(output.at("dims").at(1), nlohmann::json({{"k", "p"}, {"v", 6}}));
  EXPECT_EQ(output.at("qualification"), "qualified");
  {
    // The artifact is self-describing: loading needs no opt-in.
    const std::string ctx_data = Serialize(ctx_model);
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
    ExpectPaddedNonZeroRuns(scoped.session(), true);
  }

  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    ExpectPaddedNonZeroRuns(scoped.session());
  }
}

TEST_F(QnnHTPBackendTests, DynamicShape_PaddedNonZero_SymbolicInput_JitAot) {
  const std::string model = BuildNonZeroModel(-1);
  ProviderOptions padded = HtpOptions();
  padded["enable_padded_dynamic_outputs"] = "1";
  const std::string ctx_path = "./qnn_dynamic_shape_symbolic_nonzero_ctx.onnx";
  std::remove(ctx_path.c_str());
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    so.AddFreeDimensionOverrideByName("N", 2);
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
    so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    ExpectPaddedNonZeroRuns(scoped.session(), true);
  }
  const ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  std::remove(ctx_path.c_str());
  const std::string ctx_data = Serialize(ctx_model);
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  so.AddFreeDimensionOverrideByName("N", 2);
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
  ExpectPaddedNonZeroRuns(scoped.session(), true);
}

TEST_F(QnnHTPBackendTests, DynamicShape_ConstantNonZero_CoreFoldsActualOutput) {
  const std::string model = BuildNonZeroModel(2, true);
  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
  // Core's default size estimate skips dynamic-output folds. This tiny fixture explicitly
  // enables the existing fold route without an output-size limit.
  so.AddConfigEntry(kOrtSessionOptionsConstantFoldingMaxOutputSizeInBytes, "0");
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  const char* names[] = {"Y"};
  const auto outputs = scoped.session().Run(Ort::RunOptions{}, nullptr, nullptr, 0, names, 1);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), std::vector<int64_t>({2, 3}));
  const int64_t* indices = outputs[0].GetTensorData<int64_t>();
  EXPECT_EQ(std::vector<int64_t>(indices, indices + 6), std::vector<int64_t>({0, 0, 1, 0, 2, 1}));
}

TEST_F(QnnHTPBackendTests, DynamicShape_PaddedNonZero_NoRuntimeInputsRejected) {
  const std::string model = BuildNonZeroModel(2, true);
  ProviderOptions padded = HtpOptions();
  padded["enable_padded_dynamic_outputs"] = "1";
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
  try {
    Ort::Session session(*ort_env, model.data(), model.size(), so);
    FAIL() << "Expected the existing no-runtime-input QNN graph restriction";
  } catch (const Ort::Exception& e) {
    EXPECT_THAT(e.what(), testing::HasSubstr("Having zero graph inputs is not supported"));
  }
}

TEST_F(QnnHTPBackendTests, DynamicShape_PaddedNonZero_Fp16PredicatePrecision) {
  const std::string model = BuildNonZeroModel();
  ProviderOptions padded = HtpOptions();
  padded["enable_padded_dynamic_outputs"] = "1";
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  std::vector<float> data{1e-8f, 1e-30f, 1.0f, 0, 0, 0};
  const std::vector<int64_t> shape{2, 3};
  Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(info, data.data(), data.size(), shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  const auto outputs = scoped.session().Run(Ort::RunOptions{}, input_names, &input, 1, output_names, 1);
  // HTP's fp32 -> fp16 mapping rounds the first two values to zero; capacity remains six.
  EXPECT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), std::vector<int64_t>({2, 6}));
  const int64_t* indices = outputs[0].GetTensorData<int64_t>();
  EXPECT_EQ(std::vector<int64_t>(indices, indices + 12),
            std::vector<int64_t>({0, -1, -1, -1, -1, -1, 2, -1, -1, -1, -1, -1}));
}

TEST_F(QnnHTPBackendTests, DynamicShape_PaddedNonZero_UnknownOutputRank) {
  ONNX_NAMESPACE::ModelProto source;
  ASSERT_TRUE(source.ParseFromString(BuildNonZeroModel()));
  source.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->clear_shape();
  const std::string model = Serialize(source);
  ProviderOptions padded = HtpOptions();
  padded["enable_padded_dynamic_outputs"] = "1";
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  ExpectPaddedNonZeroRuns(scoped.session(), true);
}

TEST_F(QnnHTPBackendTests, DynamicShape_PaddedNonZero_ConsumerRejectedWithoutFallback) {
  ONNX_NAMESPACE::ModelProto source;
  ASSERT_TRUE(source.ParseFromString(BuildNonZeroModel()));
  auto* graph = source.mutable_graph();
  auto* transpose = graph->add_node();
  transpose->set_op_type("Transpose");
  transpose->add_input("Y");
  transpose->add_output("I");
  auto* perm = transpose->add_attribute();
  perm->set_name("perm");
  perm->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INTS);
  perm->add_ints(1);
  perm->add_ints(0);
  graph->mutable_output(0)->mutable_type()->mutable_tensor_type()->clear_shape();
  SetTensorType(graph->mutable_output(0), "I", ONNX_NAMESPACE::TensorProto_DataType_INT64, {-1, 2});
  const std::string model = Serialize(source);
  ProviderOptions padded = HtpOptions();
  padded["enable_padded_dynamic_outputs"] = "1";
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, padded);
  EXPECT_THROW(Ort::Session(*ort_env, model.data(), model.size(), so), Ort::Exception);
}

// Keeps the platform default prepare-thread count (multithreaded finalize on Windows ARM64).
TEST_F(QnnHTPBackendTests, DynamicShape_DefaultPrepareThreads_Jit) {
  const std::string model = BuildChainModel(2);
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions(/*single_prepare_thread=*/false));
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  ExpectChainRuns(scoped.session(), 2);
  EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
}

TEST_F(QnnHTPBackendTests, DynamicShape_DefaultPrepareThreads_UnusedInputStaticPath) {
  QnnScopedTempDir temp_dir;
  const std::string ctx_path = (temp_dir.path() / "native_contract_ctx.onnx").string();
  const std::string model = BuildModelWithUnusedInput();
  for (bool prepare_and_load : {false, true}) {
    SCOPED_TRACE(prepare_and_load);
    std::remove(ctx_path.c_str());
    {
      QnnTestLogCapture capture;
      Ort::SessionOptions so;
      AttachQnnTestLogCapture(so, capture);
      so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
      so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
      so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
      so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
      if (prepare_and_load) {
        so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
      }
      RegisteredEpDeviceUniquePtr ep;
      RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions(/*single_prepare_thread=*/false));
      ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
      EXPECT_GT(capture.CountContaining("Using default number threads for graph prepare:"), 0u);
      EXPECT_EQ(capture.CountContaining("Only using single thread for graph prepare"), 0u);
#endif
      if (prepare_and_load) {
        EXPECT_GT(capture.CountContaining("prepare_and_load mode: reloading compiled context"), 0u);
      }
      ExpectChainRuns(scoped.session(), 2);
      EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
      ExpectChainRuns(scoped.session(), 2);
    }
    auto ctx_model = LoadModel(ctx_path);
    ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    const std::string data = Serialize(ctx_model);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, data.data(), data.size(), so));
    ExpectChainRuns(scoped.session(), 2);
  }
}

#if (!defined(__aarch64__) && !defined(_M_ARM64) && !defined(_M_ARM64EC)) || \
    defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
// Multi-SoC static compilation also omits shape contracts.
TEST_F(QnnHTPBackendTests, DynamicShape_MultiSoc_StaticWithoutContract) {
  ProviderOptions options = HtpOptions();
  options["htp_arch"] = "68,73,81";
#ifdef _WIN32
  options["soc_model"] = "37,60,88";
#else
  options["soc_model"] = "30,43,87";
#endif
#if defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
  options["enable_htp_cross_device_prepare"] = "1";
#endif
  const std::string ctx_path = "./qnn_dynamic_shape_multi_soc_ctx.onnx";
  std::remove(ctx_path.c_str());
  const std::string model = BuildChainModel(2);
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
    so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, options);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  }
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  std::remove(ctx_path.c_str());
  ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
}

TEST_F(QnnHTPBackendTests, DynamicShape_MultiSoc_UnusedInputStaticPath) {
  ProviderOptions options = HtpOptions();
  options["htp_arch"] = "68,73,81";
#ifdef _WIN32
  options["soc_model"] = "37,60,88";
#else
  options["soc_model"] = "30,43,87";
#endif
#if defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
  options["enable_htp_cross_device_prepare"] = "1";
#endif
  QnnScopedTempDir temp_dir;
  const std::string ctx_path = (temp_dir.path() / "multi_soc_contract_ctx.onnx").string();
  const std::string model = BuildModelWithUnusedInput();
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
    so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, options);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  }
  auto ctx_model = LoadModel(ctx_path);
  ASSERT_EQ(FindContractAttr(ctx_model), nullptr);
}
#endif

// Artifacts with different compiled input shapes share one context binary. The second session's
// shared-context fast path must still validate its own wrapper signature and artifact contract.
TEST_F(QnnHTPBackendTests, DynamicShape_SharedContext_PerArtifactSignature) {
#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)) && \
    !(QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 34))
  GTEST_SKIP() << "HTP weight sharing on ARM64 requires QNN API version >= 2.34.";
#elif defined(__ANDROID__)
  GTEST_SKIP() << "Weight sharing on Android devices is disabled";
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  QNN_SKIP_TEST_IF_NO_PLATFORM_ATTRS();
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  ProviderOptions options = HtpOptions();
#if !defined(__aarch64__) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
  options["soc_model"] = std::to_string(QNN_SOC_MODEL_SC8380XP);  // Weight sharing needs v73+.
#endif
  const std::string ctx_a = "./qnn_dynamic_shape_shared_a_ctx.onnx";
  const std::string ctx_b = "./qnn_dynamic_shape_shared_b_ctx.onnx";
  const std::string bin_a = "./qnn_dynamic_shape_shared_a_ctx_qnn.bin";
  const std::string bin_b = "./qnn_dynamic_shape_shared_b_ctx_qnn.bin";
  auto cleanup = [&]() {
    for (const std::string& f : {ctx_a, ctx_b, bin_a, bin_b}) {
      std::remove(f.c_str());
    }
  };
  cleanup();
  const std::string model_a = BuildChainModel(2);
  // Graphs sharing one QNN context need distinct tensor names.
  const std::string model_b = RenameTensors(BuildChainModel(3), "_b");
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "0");
    so.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_a.c_str());
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, options);
    ScopedOrtSession scoped_a(std::move(ep), Ort::Session(*ort_env, model_a.data(), model_a.size(), so));
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_b.c_str());
    so.AddConfigEntry(kOrtSessionOptionStopShareEpContexts, "1");
    Ort::Session session_b(*ort_env, model_b.data(), model_b.size(), so);
  }
  ASSERT_TRUE(std::filesystem::exists(ctx_a));
  ASSERT_TRUE(std::filesystem::exists(ctx_b));
  // Each artifact retains its compiled input signature despite sharing the context binary.
  ONNX_NAMESPACE::ModelProto ctx_model_a = LoadModel(ctx_a);
  ONNX_NAMESPACE::ModelProto ctx_model_b = LoadModel(ctx_b);
  ASSERT_EQ(FindContractAttr(ctx_model_a), nullptr);
  ASSERT_EQ(FindContractAttr(ctx_model_b), nullptr);
  ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(ctx_model_a));
  ASSERT_NO_FATAL_FAILURE(AddExactShapeContract(ctx_model_b));
  ASSERT_NE(FindContractAttr(ctx_model_a), nullptr);
  ASSERT_NE(FindContractAttr(ctx_model_b), nullptr);
  EXPECT_THAT(FindContractAttr(ctx_model_a)->s(), testing::HasSubstr("\"dims\":[2,3,4]"));
  EXPECT_THAT(FindContractAttr(ctx_model_b)->s(), testing::HasSubstr("\"dims\":[3,3,4]"));

  // Loading a weight-shared context is not supported by the x86_64 HTP simulator.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  for (const std::string mode : {"valid", "bad_version", "missing_physical"}) {
    SCOPED_TRACE(mode);
    ONNX_NAMESPACE::ModelProto current_b = ctx_model_b;
    std::string expected_error;
    if (mode != "valid") {
      auto* attr = FindContractAttr(current_b);
      ASSERT_NE(attr, nullptr);
      nlohmann::json encoded = nlohmann::json::parse(attr->s());
      if (mode == "bad_version") {
        encoded["version"] = 99;
        expected_error = "unsupported shape contract version";
      } else {
        encoded["physical"] = nlohmann::json::array();
        expected_error = "no physical bindings to verify";
      }
      attr->set_s(encoded.dump());
    }
    {
      std::ofstream output(ctx_b, std::ios::binary);
      ASSERT_TRUE(output.good());
      ASSERT_TRUE(current_b.SerializeToOstream(&output));
    }

    Ort::SessionOptions so_a;
    so_a.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so_a, kQnnExecutionProvider, options);
    Ort::SessionOptions so_b;
    so_b.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
    so_b.AddConfigEntry(kOrtSessionOptionStopShareEpContexts, "1");
    so_b.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(ep.get())}, options);
#if defined(_WIN32)
    const std::wstring path_a(ctx_a.begin(), ctx_a.end());
    const std::wstring path_b(ctx_b.begin(), ctx_b.end());
#else
    const std::string& path_a = ctx_a;
    const std::string& path_b = ctx_b;
#endif
    ScopedOrtSession scoped_a(std::move(ep), Ort::Session(*ort_env, path_a.c_str(), so_a));
    ExpectChainRuns(scoped_a.session(), 2);
    // Loading A cached B's physical graph. B must restore its own contract even on that fast path.
    if (expected_error.empty()) {
      Ort::Session session_b(*ort_env, path_b.c_str(), so_b);  // Borrows the EP device from scoped_a.
      ExpectChainRuns(session_b, 3, {}, "_b");
      EXPECT_THROW(RunChain(session_b, MakeInput(2, 0), {2, 3, 4}, nullptr, "_b"), Ort::Exception);
    } else {
      try {
        Ort::Session session_b(*ort_env, path_b.c_str(), so_b);
        ADD_FAILURE() << "Cached graph accepted " << mode << " contract";
      } catch (const Ort::Exception& e) {
        EXPECT_THAT(e.what(), testing::HasSubstr(expected_error));
      }
      ExpectChainRuns(scoped_a.session(), 2);  // Failure must not damage the other graph.
    }
  }
#endif
  cleanup();
}

// Qualification probes for reusing ORT's standard shape inference through the public, load-only
// Model Editor route (CreateModelEditorSessionFromArray without FinalizeModelEditorSession).
// Complement the production adapter/dispatcher coverage in component/qnn_shape_inference_test.cc.
namespace {

std::string BuildInferenceProbeModel(const std::vector<int64_t>& x_dims, const std::vector<std::string>& x_symbols,
                                     const char* op) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  auto* graph = model.mutable_graph();
  graph->set_name("shape_inference_probe");
  SetTensorType(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, x_dims, x_symbols);
  auto* y = graph->add_output();
  y->set_name("Y");  // No type or shape: standard inference must supply it.
  auto* node = graph->add_node();
  node->set_op_type(op);
  node->set_name("probe");
  node->add_input("X");
  node->add_output("Y");
  std::string data;
  model.SerializeToString(&data);
  return data;
}

// Loads the model without initializing the session and returns the inferred output shape.
struct LoadOnlyView {
  OrtSession* session = nullptr;
  std::vector<int64_t> y_dims;
  std::vector<std::string> y_symbols;
  ONNXTensorElementDataType y_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;

  LoadOnlyView(const std::string& model, Ort::SessionOptions& so) {
    const OrtApi& api = Ort::GetApi();
    Ort::ThrowOnError(api.GetModelEditorApi()->CreateModelEditorSessionFromArray(*ort_env, model.data(), model.size(),
                                                                                 so, &session));
    OrtTypeInfo* type_info = nullptr;
    Ort::ThrowOnError(api.SessionGetOutputTypeInfo(session, 0, &type_info));
    Ort::TypeInfo owned(type_info);
    auto tensor = owned.GetTensorTypeAndShapeInfo();
    y_dtype = tensor.GetElementType();
    y_dims = tensor.GetShape();
    for (const char* sym : tensor.GetSymbolicDimensions()) {
      y_symbols.push_back(sym != nullptr ? sym : "");
    }
  }
  ~LoadOnlyView() { Ort::GetApi().ReleaseSession(session); }
  LoadOnlyView(const LoadOnlyView&) = delete;
  LoadOnlyView& operator=(const LoadOnlyView&) = delete;
};

Ort::SessionOptions ProbeOptions() {
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(1);
  so.SetInterOpNumThreads(1);
  return so;
}

}  // namespace

// A concrete-input view infers downstream shapes at load time, and the session is not runnable.
TEST(QnnShapeInferenceAdapterProbe, LoadOnlyViewInfersWithoutInitialization) {
  Ort::SessionOptions so = ProbeOptions();
  LoadOnlyView view(BuildInferenceProbeModel({2, 3}, {}, "Transpose"), so);
  EXPECT_EQ(view.y_dtype, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  EXPECT_EQ(view.y_dims, std::vector<int64_t>({3, 2}));

  std::vector<float> x(6, 1.0f);
  const std::vector<int64_t> shape = {2, 3};
  Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(info, x.data(), x.size(), shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  OrtValue* output = nullptr;
  const OrtValue* inputs[] = {input};
  OrtStatus* run = Ort::GetApi().Run(view.session, nullptr, input_names, inputs, 1, output_names, 1, &output);
  EXPECT_NE(run, nullptr) << "a load-only session must not be runnable before FinalizeModelEditorSession";
  Ort::GetApi().ReleaseStatus(run);
}

// Free-dimension overrides are applied during initialization, not at load: the view keeps the
// symbol. An adapter must therefore construct the view with specialized input shapes.
TEST(QnnShapeInferenceAdapterProbe, LoadOnlyViewIgnoresFreeDimensionOverride) {
  Ort::SessionOptions so = ProbeOptions();
  so.AddFreeDimensionOverrideByName("N", 2);
  LoadOnlyView view(BuildInferenceProbeModel({-1, 3}, {"N", ""}, "Transpose"), so);
  ASSERT_EQ(view.y_dims.size(), 2u);
  EXPECT_EQ(view.y_dims[0], 3);
  EXPECT_EQ(view.y_dims[1], -1);
  ASSERT_EQ(view.y_symbols.size(), 2u);
  EXPECT_EQ(view.y_symbols[1], "N");
}

// Standard inference cannot derive a data-dependent count from input dims; the EP-local overlay
// remains responsible for capacity inference.
TEST(QnnShapeInferenceAdapterProbe, LoadOnlyViewLeavesNonZeroCountUnresolved) {
  Ort::SessionOptions so = ProbeOptions();
  LoadOnlyView view(BuildInferenceProbeModel({2, 3}, {}, "NonZero"), so);
  EXPECT_EQ(view.y_dtype, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  ASSERT_EQ(view.y_dims.size(), 2u);
  EXPECT_EQ(view.y_dims[0], 2);
  EXPECT_EQ(view.y_dims[1], -1);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
