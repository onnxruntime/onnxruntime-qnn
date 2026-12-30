// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/gemm/gemm_utils.h"

namespace onnxruntime::test {
namespace {

using namespace qnn;

struct GemmValidatedTensor {
  std::string name;
  Qnn_TensorType_t type;
  Qnn_DataType_t dtype;
  std::vector<uint32_t> dims;
  std::vector<float> fp32_values;
};

struct GemmValidatedOp {
  std::string type;
  std::vector<GemmValidatedTensor> inputs;
  std::vector<GemmValidatedTensor> outputs;
  std::vector<uint32_t> perm;
};

GemmValidatedTensor MakeGemmValidatedTensor(const Qnn_Tensor_t& tensor) {
  const auto* dims = GetQnnTensorDims(tensor);
  GemmValidatedTensor result{GetQnnTensorName(tensor), GetQnnTensorType(tensor), GetQnnTensorDataType(tensor), {dims, dims + GetQnnTensorRank(tensor)}, {}};
  if (result.type == QNN_TENSOR_TYPE_STATIC && result.dtype == QNN_DATATYPE_FLOAT_32) {
    const auto& data = GetQnnTensorClientBuf(tensor);
    if (data.data && data.dataSize % sizeof(float) == 0) {
      result.fp32_values.resize(data.dataSize / sizeof(float));
      std::memcpy(result.fp32_values.data(), data.data, data.dataSize);
    }
  }
  return result;
}

Qnn_ErrorHandle_t RecordGemmValidation(Qnn_BackendHandle_t user_data, Qnn_OpConfig_t config) {
  auto& calls = *reinterpret_cast<std::vector<GemmValidatedOp>*>(user_data);
  const auto& op = config.v1;
  GemmValidatedOp v{op.typeName, {}, {}, {}};
  for (uint32_t i = 0; i < op.numOfInputs; ++i) v.inputs.push_back(MakeGemmValidatedTensor(op.inputTensors[i]));
  for (uint32_t i = 0; i < op.numOfOutputs; ++i) v.outputs.push_back(MakeGemmValidatedTensor(op.outputTensors[i]));
  for (uint32_t i = 0; i < op.numOfParams; ++i) {
    const auto& param = op.params[i];
    if (param.paramType == QNN_PARAMTYPE_TENSOR && std::string_view(param.name) == "perm") {
      const auto& data = GetQnnTensorClientBuf(param.tensorParam);
      if (data.data && data.dataSize % sizeof(uint32_t) == 0) {
        v.perm.resize(data.dataSize / sizeof(uint32_t));
        std::memcpy(v.perm.data(), data.data, data.dataSize);
      }
    }
  }
  calls.push_back(std::move(v));
  return QNN_SUCCESS;
}

MockNodeUnit BuildGemmComponentNodeUnit(const std::vector<OrtNodeUnitIODef>& inputs,
                                        const std::vector<int64_t>& output, bool trans_a, bool trans_b,
                                        std::string_view float_attr, float float_value) {
  auto impl = std::make_unique<detail::MockNodeUnitImpl>();
  InstallFakeGraphApiStubs(impl->ctor_api);
  // FakeOpAttr already handles integer attrs. Extend only this fixture's ReadOpAttr
  // entry for the exact FLOAT attr. The C API uses a size probe before the read.
  struct GemmFloatAttribute {
    std::string name;
    float value;
  };
  thread_local GemmFloatAttribute floating;
  using ReadOpAttrFn = decltype(impl->ctor_api.ReadOpAttr);
  thread_local ReadOpAttrFn read_non_float = nullptr;
  read_non_float = impl->ctor_api.ReadOpAttr;
  impl->ctor_api.ReadOpAttr = [](const OrtOpAttr* attr, OrtOpAttrType expected, void* buffer, size_t size,
                                 size_t* out_size) noexcept -> OrtStatus* {
    if (attr == reinterpret_cast<const OrtOpAttr*>(&floating) && expected == OrtOpAttrType::ORT_OP_ATTR_FLOAT) {
      *out_size = sizeof(floating.value);
      if (buffer && size >= *out_size) std::memcpy(buffer, &floating.value, *out_size);
      return nullptr;
    }
    return read_non_float(attr, expected, buffer, size, out_size);
  };
  using GetAttrFn = decltype(impl->ctor_api.Node_GetAttributeByName);
  thread_local GetAttrFn get_integer_attr = nullptr;
  get_integer_attr = impl->ctor_api.Node_GetAttributeByName;
  floating = {std::string(float_attr), float_value};
  impl->ctor_api.Node_GetAttributeByName = [](const OrtNode* node, const char* name,
                                              const OrtOpAttr** attribute) noexcept -> OrtStatus* {
    if (floating.name == name) {
      *attribute = reinterpret_cast<const OrtOpAttr*>(&floating);
      return nullptr;
    }
    return get_integer_attr(node, name, attribute);
  };
  using GetAttrTypeFn = decltype(impl->ctor_api.OpAttr_GetType);
  thread_local GetAttrTypeFn get_attr_type = nullptr;
  get_attr_type = impl->ctor_api.OpAttr_GetType;
  impl->ctor_api.OpAttr_GetType = [](const OrtOpAttr* attr, OrtOpAttrType* type) noexcept -> OrtStatus* {
    if (attr == reinterpret_cast<const OrtOpAttr*>(&floating)) {
      *type = OrtOpAttrType::ORT_OP_ATTR_FLOAT;
      return nullptr;
    }
    return get_attr_type(attr, type);
  };

  FakeNode node;
  node.name = "Gemm_node";
  node.op_type = "Gemm";
  node.since_version = 13;
  for (const auto& input : inputs) node.inputs.push_back(detail::AddFakeVi(*impl, input.name, input.type, input.shape));
  node.outputs.push_back(detail::AddFakeVi(*impl, "Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output));
  for (const auto& [name, value] : {std::pair{"transA", trans_a}, std::pair{"transB", trans_b}}) {
    if (value) {
      impl->attrs.push_back(FakeOpAttr::MakeInt64(name, 1));
      node.attrs.emplace(name, &impl->attrs.back());
    }
  }
  impl->nodes.push_back(std::move(node));
  impl->global_guard = std::make_unique<OrtGlobalApiOverride>(&impl->ctor_api);
  impl->unit = std::make_unique<OrtNodeUnit>(impl->nodes.back().AsNode(), impl->ctor_api);
  return MockNodeUnit(std::move(impl));
}

void AssertGemmValidatedTensor(const GemmValidatedTensor& tensor, const std::vector<uint32_t>& shape,
                               Qnn_TensorType_t storage) {
  EXPECT_EQ(tensor.dtype, QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(tensor.dims, shape);
  EXPECT_EQ(tensor.type, storage);
}

const GemmValidatedOp* GetGemmValidatedOp(const std::vector<GemmValidatedOp>& calls, std::string_view op,
                                          std::string_view output) {
  const auto it = std::find_if(calls.begin(), calls.end(), [&](const auto& v) {
    return v.type == op && !v.outputs.empty() && v.outputs[0].name == output;
  });
  return it == calls.end() ? nullptr : &*it;
}

void RunGemmComponentValidation(std::vector<TestInputDef<float>> input_defs, uint32_t m, uint32_t k, uint32_t n,
                                bool trans_a = false, bool trans_b = false,
                                std::string_view float_attr = {}, float value = 1.0f,
                                std::string_view reject = {}) {
  std::vector<OrtNodeUnitIODef> inputs;
  g_mock_init_reg.clear();
  std::vector<GemmValidatedOp> calls;
  OpBuilderTestContext fixture;
  fixture.qnn_interface.backendValidateOpConfig = RecordGemmValidation;
  fixture.backend_handle = reinterpret_cast<Qnn_BackendHandle_t>(&calls);
  fixture.output_info.names = {"Y"};
  fixture.output_info.indices.emplace("Y", 0);
  for (size_t i = 0; i < input_defs.size(); ++i) {
    const auto& input = input_defs[i];
    const std::string name(1, static_cast<char>('A' + i));
    if (input.IsInitializer()) {
      g_mock_init_reg.AddTensorFloat(name, input.GetShape(), input.GetRawData());
    } else {
      fixture.input_info.names.push_back(name);
      fixture.input_info.indices.emplace(name, fixture.input_info.indices.size());
    }
    inputs.push_back(MakeMockIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, input.GetShape()));
  }
  SetupMockInitRegistryStubs(fixture);
  auto wrapper = fixture.CreateWrapper({}, QnnBackendType::CPU);
  auto unit = BuildGemmComponentNodeUnit(inputs, {m, n}, trans_a, trans_b, float_attr, value);
  const auto* gemm = GetOpBuilder("Gemm");
  ASSERT_NE(gemm, nullptr);
  auto status = gemm->IsOpSupported(*wrapper, unit, fixture.ort_logger);
  if (!reject.empty()) {
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find(reject), std::string::npos) << status.GetErrorMessage();
    EXPECT_TRUE(calls.empty());
    return;
  }
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  const bool bias = input_defs.size() == 3 && !(float_attr == "beta" && value == 0.0f);
  const auto bias_shape = bias ? input_defs[2].GetShape() : std::vector<int64_t>{};
  const bool add = bias && bias_shape != std::vector<int64_t>{n} && bias_shape != std::vector<int64_t>{1, n};
  const bool transposed_b = !trans_b && !input_defs[1].IsInitializer();
  ASSERT_EQ(calls.size(), static_cast<size_t>(1 + add + trans_a + transposed_b));
  const auto* fc = GetGemmValidatedOp(calls, "FullyConnected", add ? "Y_fc" : "Y");
  ASSERT_NE(fc, nullptr);
  ASSERT_EQ(fc->inputs.size(), bias && !add ? 3u : 2u);
  AssertGemmValidatedTensor(fc->outputs.at(0), {m, n}, add ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_READ);
  AssertGemmValidatedTensor(fc->inputs[0], {m, k}, trans_a ? QNN_TENSOR_TYPE_NATIVE : QNN_TENSOR_TYPE_APP_WRITE);
  AssertGemmValidatedTensor(fc->inputs[1], {n, k}, input_defs[1].IsInitializer() ? QNN_TENSOR_TYPE_STATIC : transposed_b ? QNN_TENSOR_TYPE_NATIVE
                                                                                                                         : QNN_TENSOR_TYPE_APP_WRITE);
  for (size_t index = 0; index < 2; ++index) {
    const bool transpose = index == 0 ? trans_a : transposed_b;
    const char* name = index == 0 ? "A" : "B";
    if (transpose) {
      const auto* op = GetGemmValidatedOp(calls, "Transpose", fc->inputs[index].name);
      ASSERT_NE(op, nullptr);
      EXPECT_EQ(op->perm, (std::vector<uint32_t>{1, 0}));
      EXPECT_EQ(op->inputs.at(0).name, name);
      AssertGemmValidatedTensor(op->inputs[0], {k, index == 0 ? m : n}, QNN_TENSOR_TYPE_APP_WRITE);
    } else {
      EXPECT_EQ(fc->inputs[index].name, name);
    }
  }
  if (input_defs[1].IsInitializer()) {
    const auto& raw = input_defs[1].GetRawData();
    std::vector<float> expected;
    for (uint32_t col = 0; col < n; ++col) {
      for (uint32_t row = 0; row < k; ++row) expected.push_back(trans_b ? raw[col * k + row] : raw[row * n + col]);
    }
    EXPECT_EQ(fc->inputs[1].fp32_values, expected);
  }
  if (add) {
    const auto* add_node = GetGemmValidatedOp(calls, "ElementWiseAdd", "Y");
    ASSERT_NE(add_node, nullptr);
    ASSERT_EQ(add_node->inputs.size(), 2u);
    EXPECT_EQ(add_node->inputs[0].name, fc->outputs[0].name);
    EXPECT_EQ(add_node->inputs[1].name, "C");
    AssertGemmValidatedTensor(add_node->inputs[1], {static_cast<uint32_t>(bias_shape[0]), static_cast<uint32_t>(bias_shape[1])},
                              QNN_TENSOR_TYPE_APP_WRITE);
    AssertGemmValidatedTensor(add_node->outputs.at(0), {m, n}, QNN_TENSOR_TYPE_APP_READ);
  } else if (bias) {
    EXPECT_EQ(fc->inputs[2].name, "C");
    AssertGemmValidatedTensor(fc->inputs[2], {n}, input_defs[2].IsInitializer() ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_APP_WRITE);
  }
}

}  // namespace

TEST(QnnUnit_Gemm_ComponentTest, Gemm_NonDefaultAlphaBeta_Unsupported_Alpha) {
  RunGemmComponentValidation({{{1, 2}, false, -10.0f, 10.0f}, {{2, 4}, false, -10.0f, 10.0f}},
                             1, 2, 4, false, false, "alpha", 1.5f, "only support alpha=1.0");
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_NonDefaultAlphaBeta_Unsupported_Beta) {
  RunGemmComponentValidation({{{1, 2}, false, -10.0f, 10.0f}, {{2, 4}, false, -10.0f, 10.0f}, {{1, 4}, false, -1.0f, 1.0f}},
                             1, 2, 4, false, false, "beta", 1.2f, "only support beta=1.0 or beta=0.0");
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_2D_Bias_MatrixBias) {
  auto inputs = MakeGemmInputs({2, 3, 4, false, false, false, false, false});
  inputs.emplace_back(std::vector<int64_t>{2, 4}, false, -1.0f, 1.0f);
  RunGemmComponentValidation(std::move(inputs), 2, 3, 4);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_2D_Bias_NoBias) {
  RunGemmComponentValidation(MakeGemmInputs({2, 3, 4, false, false, false, false, false}), 2, 3, 4);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_Dynamic_A_B_Bias) {
  RunGemmComponentValidation(MakeGemmInputs({1, 6, 4, false, false}), 1, 6, 4);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_Static_B_And_Bias) {
  RunGemmComponentValidation(MakeGemmInputs({1, 6, 4, true, true}), 1, 6, 4);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_ZeroBeta_Static_B_And_Bias) {
  RunGemmComponentValidation(MakeGemmInputs({1, 6, 4, true, true}), 1, 6, 4, false, false, "beta", 0.0f);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_TransAB_Static_B_And_Bias) {
  RunGemmComponentValidation(MakeGemmInputs({1, 6, 4, true, true, true, true}), 1, 6, 4, true, true);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_TransAB_Dynamic_B_And_Bias) {
  RunGemmComponentValidation(MakeGemmInputs({1, 6, 4, false, false, true, true}), 1, 6, 4, true, true);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_Broadcast_Bias_DynamicInputs) {
  RunGemmComponentValidation(MakeGemmInputs(kBroadcastDynamic.shape), 2, 4, 3);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_Broadcast_Bias_DynamicA_StaticB_DynamicC) {
  RunGemmComponentValidation(MakeGemmInputs(kBroadcastStaticB.shape), 2, 4, 3);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_Broadcast_Bias_DynamicA_StaticB_StaticC) {
  RunGemmComponentValidation(MakeGemmInputs(kBroadcastStaticBC.shape), 2, 4, 3);
}

TEST(QnnUnit_Gemm_ComponentTest, Gemm_ColumnBroadcast_DynamicC) {
  RandomValueGenerator random{RandomValueGenerator::RandomSeedType{2345}};
  const std::vector<int64_t> a{2, 4}, b{4, 3}, c{2, 1};
  auto a_values = random.Uniform<float>(a, -1.0f, 1.0f);
  auto b_values = random.Uniform<float>(b, -1.0f, 1.0f);
  auto c_values = random.Uniform<float>(c, -1.0f, 1.0f);
  RunGemmComponentValidation({{a, false, std::move(a_values)}, {b, true, std::move(b_values)}, {c, false, std::move(c_values)}},
                             2, 4, 3);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
