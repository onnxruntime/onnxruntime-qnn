// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Dynamic-input-shape integration tests (public API only): exact-static and explicit-S JIT,
// AOT contract export/restore, preparation paths and fatal-initialization propagation.
// NonZero is covered only as an opt-in padded graph output.

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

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
  graph->set_name("dynamic_shape_p1_chain");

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
  for (float offset : {0.0f, 5.0f}) {  // Different data at the same S.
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

// X float [2,3] -> NonZero -> Y int64 [2,-1] (dynamic declaration, as in source models).
std::string BuildNonZeroModel() {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);
  auto* graph = model.mutable_graph();
  graph->set_name("dynamic_shape_padded_nonzero");
  SetTensorType(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2, 3});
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
void ExpectPaddedNonZeroRuns(Ort::Session& session) {
  const std::vector<std::vector<float>> inputs = {
      {0, 0, 0, 0, 0, 0}, {1, 0, 3, 0, 5, 0}, {1, 1, 1, 1, 1, 1}};
  Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  const std::vector<int64_t> x_shape = {2, 3};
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

// Generates an embedded-mode EPContext model and returns its path.
std::string GenerateContextModel(const std::string& model_data, const std::string& ctx_path,
                                 bool prepare_only = false, int64_t symbolic_override = -1) {
  std::remove(ctx_path.c_str());
  Ort::SessionOptions so;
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

// Exact-static JIT: full QNN claim (fallback disabled), repeated same-S Runs.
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

// Symbolic graph input specialized to explicit S through the existing named-dimension override.
TEST_F(QnnHTPBackendTests, DynamicShape_SymbolicExplicitS_Jit) {
  const std::string model = BuildChainModel(-1);
  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  so.AddFreeDimensionOverrideByName("N", 2);
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
  ExpectChainRuns(scoped.session(), 2);

  // A different external S is rejected (no profile switching or recompilation).
  EXPECT_THROW(RunChain(scoped.session(), MakeInput(3, 0), {3, 3, 4}), Ort::Exception);
  ExpectChainRuns(scoped.session(), 2);
}

// AOT: the versioned contract is exported and restored in a fresh Session without the source model.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_ContractExportAndLoad) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_aot_ctx.onnx");
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  ONNX_NAMESPACE::AttributeProto* contract = FindContractAttr(ctx_model);
  ASSERT_NE(contract, nullptr);
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"schema\":\"qnn.shape_contract\""));
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"version\":1"));
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"signature\":[{"));

  Ort::SessionOptions so;
  so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  const std::string ctx_data = Serialize(ctx_model);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
  ExpectChainRuns(scoped.session(), 2);
  EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
  ExpectChainRuns(scoped.session(), 2);
  std::remove(ctx_path.c_str());
}

// AOT wrapper inputs carry numeric S when generated from an explicit-S symbolic model, so loading
// needs no override.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_SymbolicExplicitS) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(-1), "./qnn_dynamic_shape_aot_sym_ctx.onnx",
                                                    /*prepare_only=*/false, /*symbolic_override=*/2);
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  std::remove(ctx_path.c_str());
  ASSERT_NE(FindContractAttr(ctx_model), nullptr);
  EXPECT_THAT(FindContractAttr(ctx_model)->s(), testing::HasSubstr("\"dims\":[2,3,4]"));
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

// A wrapper whose effective inputs no longer carry S fails initialization, because Session input
// validation would otherwise accept a different external shape.
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_WrapperSignatureMismatchFails) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_aot_sig_ctx.onnx");
  const ONNX_NAMESPACE::ModelProto original = LoadModel(ctx_path);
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
    // The override that matches S restores the contract.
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
TEST_F(QnnHTPBackendTests, DynamicShape_Aot_InvalidContractsFailInitialization) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_aot_bad_ctx.onnx");
  const ONNX_NAMESPACE::ModelProto original = LoadModel(ctx_path);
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
                                 s.replace(s.find("\"x\",\"v\":3"), 9, "\"x\",\"v\":5");
                               }),
                               disable_fallback, "does not match wrapper");
    ExpectSessionCreationFails(with_contract([](std::string& s) {
                                 const size_t begin = s.find("\"physical\":[");
                                 s.replace(begin, s.find("],\"schema\"", begin) + 1 - begin, "\"physical\":[]");
                               }),
                               disable_fallback, "no physical bindings to verify");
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

// prepare_only exports a complete contract even though runtime I/O setup is skipped; a separate
// loaded Session restores it and runs.
TEST_F(QnnHTPBackendTests, DynamicShape_PrepareOnly_ExportsCompleteContract) {
  const std::string ctx_path = GenerateContextModel(BuildChainModel(2), "./qnn_dynamic_shape_prepare_only_ctx.onnx",
                                                    /*prepare_only=*/true);
  ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
  ONNX_NAMESPACE::AttributeProto* contract = FindContractAttr(ctx_model);
  ASSERT_NE(contract, nullptr);
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"physical\":[{"));
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"outputs\":[{"));

  Ort::SessionOptions so;
  RegisteredEpDeviceUniquePtr ep;
  RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
  const std::string ctx_data = Serialize(ctx_model);
  ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
  ExpectChainRuns(scoped.session(), 2);
  std::remove(ctx_path.c_str());
}

// prepare_and_load replaces compile-time models during initialization; the owned contract
// survives and is revalidated against the reloaded graph.
TEST_F(QnnHTPBackendTests, DynamicShape_PrepareAndLoad_KeepsContract) {
  for (bool persist : {false, true}) {
    const std::string ctx_path = "./qnn_dynamic_shape_prepare_and_load_ctx.onnx";
    std::remove(ctx_path.c_str());
    const std::string model = BuildChainModel(2);
    Ort::SessionOptions so;
    so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
    if (persist) {
      so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
      so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
      so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    }
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, model.data(), model.size(), so));
    ExpectChainRuns(scoped.session(), 2);
    EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
    if (persist) {
      ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
      EXPECT_NE(FindContractAttr(ctx_model), nullptr);
      std::remove(ctx_path.c_str());
    }
  }
}

// offload_graph_io_quantization (the default) renames QNN graph I/O; the contract's physical
// bindings must still match after JIT, AOT load and prepare_and_load reload.
TEST_F(QnnHTPBackendTests, DynamicShape_OffloadGraphIo_JitAotPrepareAndLoad) {
  const std::string model = BuildQdqTransposeModel(2);
  ProviderOptions options = HtpOptions();
  options["offload_graph_io_quantization"] = "1";
  const std::vector<int64_t> y_shape = {2, 4, 3};
  auto run_session = [&](const std::string& data, Ort::SessionOptions& so) {
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, options);
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, data.data(), data.size(), so));
    ExpectChainRuns(scoped.session(), 2, y_shape);
    EXPECT_THROW(RunChain(scoped.session(), MakeInput(2, 0), {4, 3, 2}), Ort::Exception);
  };

  {
    Ort::SessionOptions so;
    run_session(model, so);
  }

  const std::string ctx_path = "./qnn_dynamic_shape_offload_ctx.onnx";
  for (bool prepare_and_load : {false, true}) {
    std::remove(ctx_path.c_str());
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ctx_path.c_str());
    so.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "1");
    if (prepare_and_load) {
      so.AddConfigEntry("ep.qnnexecutionprovider.enable_htp_prepare_and_load", "1");
    }
    run_session(model, so);  // JIT, or JIT followed by in-session reload.
    ONNX_NAMESPACE::ModelProto ctx_model = LoadModel(ctx_path);
    ASSERT_NE(FindContractAttr(ctx_model), nullptr);
    // The renames this test depends on actually happened.
    bool has_overrides = false;
    for (const auto& node : ctx_model.graph().node()) {
      for (const auto& attr : node.attribute()) {
        has_overrides |= node.op_type() == "EPContext" && attr.name() == "io_name_overrides";
      }
    }
    EXPECT_TRUE(has_overrides);
    std::remove(ctx_path.c_str());
    Ort::SessionOptions load_so;
    run_session(Serialize(ctx_model), load_so);
  }
}

// Keeps the platform default prepare-thread count (multithreaded finalize on Windows ARM64).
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
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"b\":6"));
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"tail\":{\"k\":\"fill\",\"v\":-1"));
  {
    // The artifact is self-describing: loading needs no opt-in.
    const std::string ctx_data = Serialize(ctx_model);
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    RegisteredEpDeviceUniquePtr ep;
    RegisterQnnEpLibrary(ep, so, kQnnExecutionProvider, HtpOptions());
    ScopedOrtSession scoped(std::move(ep), Ort::Session(*ort_env, ctx_data.data(), ctx_data.size(), so));
    ExpectPaddedNonZeroRuns(scoped.session());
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

#if (!defined(__aarch64__) && !defined(_M_ARM64) && !defined(_M_ARM64EC)) || \
    defined(QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE)
// Multi-SoC generation compiles once per SoC; the exported contract comes from the final model.
TEST_F(QnnHTPBackendTests, DynamicShape_MultiSoc_ExportsContract) {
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
  ONNX_NAMESPACE::AttributeProto* contract = FindContractAttr(ctx_model);
  ASSERT_NE(contract, nullptr);
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"physical\":[{"));
  EXPECT_THAT(contract->s(), testing::HasSubstr("\"dims\":[2,3,4]"));
}
#endif

// Two artifacts with different S share one context binary. The second session takes the
// shared-context fast path and must still validate against its own wrapper's S.
TEST_F(QnnHTPBackendTests, DynamicShape_SharedContext_PerArtifactSignature) {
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
  // Each artifact carries its own S even though both graphs live in one context binary.
  ONNX_NAMESPACE::ModelProto ctx_model_a = LoadModel(ctx_a);
  ONNX_NAMESPACE::ModelProto ctx_model_b = LoadModel(ctx_b);
  ASSERT_NE(FindContractAttr(ctx_model_a), nullptr);
  ASSERT_NE(FindContractAttr(ctx_model_b), nullptr);
  EXPECT_THAT(FindContractAttr(ctx_model_a)->s(), testing::HasSubstr("\"dims\":[2,3,4]"));
  EXPECT_THAT(FindContractAttr(ctx_model_b)->s(), testing::HasSubstr("\"dims\":[3,3,4]"));

  // Loading a weight-shared context is not supported by the x86_64 HTP simulator.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  {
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
    Ort::Session session_b(*ort_env, path_b.c_str(), so_b);  // Borrows the EP device from scoped_a.
    ExpectChainRuns(scoped_a.session(), 2);
    ExpectChainRuns(session_b, 3, {}, "_b");
    EXPECT_THROW(RunChain(session_b, MakeInput(2, 0), {2, 3, 4}, nullptr, "_b"), Ort::Exception);
  }
#endif
  cleanup();
}

// Qualification probes for reusing ORT's standard shape inference through the public, load-only
// Model Editor route (CreateModelEditorSessionFromArray without FinalizeModelEditorSession).
// They record what the route provides on this ORT version; no EP path uses it yet.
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
// symbol. An adapter must therefore construct the view with concrete S inputs.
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
// remains responsible for the capacity P.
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
