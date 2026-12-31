// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/gemm/gemm_utils.h"

namespace onnxruntime::test {
namespace {

using namespace qnn;

template <typename T>
const OrtValueInfo* MakeGemmSnapshotInitializer(const std::string& name, const std::vector<int64_t>& dims,
                                                ONNXTensorElementDataType type, const std::vector<T>& values) {
  MockInitSpec spec;
  spec.elem_type = type;
  spec.dims = dims;
  spec.raw_bytes.resize(values.size() * sizeof(T));
  std::memcpy(spec.raw_bytes.data(), values.data(), spec.raw_bytes.size());
  return g_mock_init_reg.Add(name, std::move(spec));
}

template <typename T>
OrtNodeUnitIODef MakeGemmQDQSnapshotInput(const std::string& name, const std::vector<int64_t>& shape,
                                          ONNXTensorElementDataType dtype, QuantParams<T> params) {
  return MakeMockQDQIODef(name, dtype, shape, g_mock_init_reg.AddScalarFloat(name + "_scale", params.scale),
                          MakeGemmSnapshotInitializer(name + "_zp", {}, dtype, std::vector<T>{params.zero_point}));
}

std::vector<FakeOpAttr> MakeGemmSnapshotAttributes(bool trans_a, bool trans_b) {
  std::vector<FakeOpAttr> attrs;
  if (trans_a) attrs.push_back(FakeOpAttr::MakeInt64("transA", 1));
  if (trans_b) attrs.push_back(FakeOpAttr::MakeInt64("transB", 1));
  return attrs;
}

std::shared_ptr<QnnBackendManager> MakeGemmQDQBlockBackendContext(OpBuilderTestContext& fixture) {
  QnnBackendManagerConfig config{};
#ifdef _WIN32
  config.backend_path = "QnnHtp.dll";
#else
  config.backend_path = "libQnnHtp.so";
#endif
  config.profiling_level = ProfilingLevel::OFF;
  config.profiling_level_etw = ProfilingLevel::OFF;
  config.context_priority = ContextPriority::NORMAL;
  config.htp_arch = QNN_HTP_DEVICE_ARCH_NONE;
  config.skip_qnn_version_check = true;
#if defined(__linux__) && !defined(__aarch64__)
  config.soc_model = QNN_SOC_MODEL_SM8850;
#endif
  auto manager = QnnBackendManager::Create(config, fixture.api_ptrs, fixture.ort_logger);
  if (!manager) return {};
  std::unordered_map<std::string, std::unique_ptr<std::vector<std::string>>> shared_tensors;
  auto status = manager->SetupBackend(false, false, false, 0, false, nullptr, shared_tensors);
  if (!status.IsOK()) {
    ADD_FAILURE() << status.GetErrorMessage();
    return {};
  }
  return manager;
}

std::unique_ptr<QnnModelWrapper> MakeGemmSnapshotWrapper(OpBuilderTestContext& fixture,
                                                         const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                                         Qnn_BackendHandle_t backend,
                                                         Qnn_ContextHandle_t context,
                                                         const std::vector<std::string>& graph_inputs,
                                                         const ModelSettings& settings) {
  utils::UniqueNameGenerator().Reset();
  fixture.qnn_interface = qnn_interface;
  fixture.backend_handle = backend;
  fixture.input_info.names = graph_inputs;
  for (size_t i = 0; i < graph_inputs.size(); ++i) fixture.input_info.indices.emplace(graph_inputs[i], i);
  fixture.output_info.names = {"Y"};
  fixture.output_info.indices.emplace("Y", 0);
  auto wrapper = fixture.CreateWrapper(settings);
  fixture.graph_emitter = fixture.backend_manager.Get()->CreateGraphEmitter();
  if (!wrapper->CreateQnnGraph(*fixture.graph_emitter, context, "test_graph")) return {};
  return wrapper;
}

template <typename T>
void AssertGemmNativeTensorData(const QnnModelWrapper& wrapper, const std::string& name,
                                const std::vector<T>& expected) {
  const auto& buffer = GetQnnTensorClientBuf(wrapper.GetQnnTensorWrapper(name).GetQnnTensor());
  ASSERT_EQ(buffer.dataSize, expected.size() * sizeof(T)) << name;
  ASSERT_NE(buffer.data, nullptr) << name;
  std::vector<T> actual(expected.size());
  std::memcpy(actual.data(), buffer.data, buffer.dataSize);
  EXPECT_EQ(actual, expected) << name;
}

template <typename T>
std::vector<T> MakeGemmSnapshotTransposedData(const std::vector<T>& input, size_t rows, size_t cols) {
  std::vector<T> output(input.size());
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < cols; ++c) output[c * rows + r] = input[r * cols + c];
  }
  return output;
}

template <typename A, typename B>
void RunGemmQDQSnapshot(const GemmQDQSpec& qdq) {
  const auto& shape = qdq.shape;
  const auto inputs = MakeGemmInputs(shape);
  const auto output_params = MakeGemmOutputQuantParams<A>(BuildGemmFp32Model(shape), 13);
  const auto ap = GetTestInputQuantParams<A>(inputs[0]);
  const auto bp = GetTestInputQuantParams<B>(inputs[1]);
  constexpr auto at = std::is_same_v<A, uint8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                                                 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  constexpr auto bt = std::is_same_v<B, uint8_t> ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                                                 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
  g_mock_init_reg.clear();
  auto a = MakeGemmQDQSnapshotInput("A", inputs[0].GetShape(), at, ap);
  auto b = MakeGemmQDQSnapshotInput("B", inputs[1].GetShape(), bt, bp);
  auto y = MakeGemmQDQSnapshotInput("Y", {shape.m, shape.n}, at, output_params);
  std::vector<OrtNodeUnitIODef> operands{a, b};
  std::vector<std::string> graph_inputs{"A"};
  std::vector<B> weight_codes;
  if (shape.static_b) {
    weight_codes.resize(inputs[1].GetRawData().size());
    QuantizeValues<float, B>(inputs[1].GetRawData(), weight_codes, inputs[1].GetShape(),
                             std::vector<float>{bp.scale}, std::vector<B>{bp.zero_point}, std::nullopt);
    MakeGemmSnapshotInitializer("B", inputs[1].GetShape(), bt, weight_codes);
  } else {
    graph_inputs.push_back("B");
  }
  if (shape.has_bias && !shape.beta_zero) {
    // Read the same helper-generated INT32 data as the runtime QDQ model for signed bias.
    const auto scale = ap.scale * bp.scale;
    operands.push_back(MakeGemmQDQSnapshotInput("C", inputs[2].GetShape(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                                                QuantParams<int32_t>{scale, 0}));
    if (shape.static_c) {
      ModelTestBuilder bias_model;
      MakeTestQDQBiasInput(bias_model, "C", inputs[2], scale, qdq.activation == GemmPrecision::U16);
      for (const auto& init : bias_model.graph_->initializer()) {
        if (init.name() != "C") continue;
        std::vector<int32_t> values(SizeOfShape(inputs[2].GetShape()));
        ASSERT_EQ(init.raw_data().size(), values.size() * sizeof(int32_t));
        std::memcpy(values.data(), init.raw_data().data(), init.raw_data().size());
        MakeGemmSnapshotInitializer("C", inputs[2].GetShape(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, values);
      }
    } else {
      graph_inputs.push_back("C");
    }
  }
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  OpBuilderTestContext fixture;
  SetupMockInitRegistryStubs(fixture);
  auto wrapper = MakeGemmSnapshotWrapper(fixture, htp.qnn_interface, htp.backend_handle, htp.context_handle,
                                         graph_inputs, {});
  ASSERT_NE(wrapper, nullptr);
  auto unit = MakeMockQDQNodeUnit("Gemm", std::move(operands), {y}, "gemm", "", 13, 0,
                                  MakeGemmSnapshotAttributes(shape.trans_a, shape.trans_b));
  const auto* gemm = GetOpBuilder("Gemm");
  ASSERT_NE(gemm, nullptr);
  const auto status = gemm->AddToModelBuilder(*wrapper, unit, fixture.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE((AssertGemmGraph<A, B>(graph, qdq, output_params, false)));
  if (shape.static_b) {
    if (!shape.trans_b) weight_codes = MakeGemmSnapshotTransposedData(weight_codes, shape.k, shape.n);
    const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
    ASSERT_EQ(fc.size(), 1u);
    AssertGemmNativeTensorData(*wrapper, GetGemmGraphInput(*fc[0], 1), weight_codes);
  }
  AssertSnapshotJson(*wrapper, ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Use the production OrtNodeUnit QDQ constructor to decode opset-21 axis and block_size.
// The maintained mock's synthesized opset-13 DQ nodes do not represent blocked ONNX weights.
MockNodeUnit BuildGemmQDQBlockNodeUnit(const std::vector<OrtNodeUnitIODef>& inputs,
                                       const OrtNodeUnitIODef& output, const GemmBlockSpec& spec) {
  auto impl = std::make_unique<detail::MockNodeUnitImpl>();
  InstallFakeGraphApiStubs(impl->ctor_api);
  FakeNode target;
  target.name = "gemm";
  target.op_type = "Gemm";
  target.since_version = 13;
  QDQ::OrtNodeGroup group;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& operand = inputs[i];
    const auto& quant = operand.quant_param.value();
    auto* pre = detail::AddFakeVi(*impl, operand.name, operand.type, operand.shape);
    auto* post = detail::AddFakeVi(*impl, operand.name + "_dq", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, operand.shape);
    FakeNode dq;
    dq.name = operand.name + "_dequantize";
    dq.op_type = "DequantizeLinear";
    dq.since_version = 21;
    dq.inputs = {pre, detail::AsFakeVi(quant.scale)};
    if (quant.zero_point) dq.inputs.push_back(detail::AsFakeVi(quant.zero_point));
    dq.outputs = {post};
    if (i == 1) {
      impl->attrs.push_back(FakeOpAttr::MakeInt64("axis", spec.trans_b ? 1 : 0));
      dq.attrs.emplace("axis", &impl->attrs.back());
      impl->attrs.push_back(FakeOpAttr::MakeInt64("block_size", spec.block_size));
      dq.attrs.emplace("block_size", &impl->attrs.back());
    }
    impl->nodes.push_back(std::move(dq));
    post->producer = &impl->nodes.back();
    group.dq_nodes.push_back(impl->nodes.back().AsNode());
    target.inputs.push_back(post);
  }
  auto* gemm_out = detail::AddFakeVi(*impl, "gemm_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output.shape);
  auto* q_out = detail::AddFakeVi(*impl, output.name, output.type, output.shape);
  const auto& qp = output.quant_param.value();
  FakeNode q;
  q.name = "output_quantize";
  q.op_type = "QuantizeLinear";
  q.since_version = 21;
  q.inputs = {gemm_out, detail::AsFakeVi(qp.scale), detail::AsFakeVi(qp.zero_point)};
  q.outputs = {q_out};
  impl->nodes.push_back(std::move(q));
  gemm_out->consumers = {&impl->nodes.back()};
  group.q_nodes.push_back(impl->nodes.back().AsNode());
  target.outputs = {gemm_out};
  for (auto attr : MakeGemmSnapshotAttributes(spec.trans_a, spec.trans_b)) {
    impl->attrs.push_back(std::move(attr));
    target.attrs.emplace(impl->attrs.back().name, &impl->attrs.back());
  }
  impl->nodes.push_back(std::move(target));
  group.target_node = impl->nodes.back().AsNode();
  group.redundant_clip_node = nullptr;
  impl->global_guard = std::make_unique<OrtGlobalApiOverride>(&impl->ctor_api);
  impl->unit = std::make_unique<OrtNodeUnit>(static_cast<const OrtGraph*>(nullptr), group, impl->ctor_api);
  return MockNodeUnit(std::move(impl));
}

void AssertGemmQDQBlockNativeWeight(const QnnModelWrapper& wrapper, const GemmGraph& graph,
                                    const GemmBlockSpec& spec, const std::vector<float>& source_scales,
                                    const std::vector<int8_t>& source_codes) {
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  ASSERT_EQ(fc.size(), 1u);
  const auto w = GetGemmGraphInput(*fc[0], 1);
  const auto& quant = wrapper.GetQnnTensorWrapper(w).GetQnnQuantParams().Get();
  ASSERT_EQ(quant.quantizationEncoding, QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK);
  const auto& block = quant.bwFloatBlockEncoding;
  EXPECT_EQ(block.bitwidth, spec.weight_bits);
  ASSERT_NE(block.blockSize, nullptr);
  EXPECT_EQ(block.blockSize[0], 1u);
  EXPECT_EQ(block.blockSize[1], static_cast<uint32_t>(spec.block_size));
  ASSERT_NE(block.floatScaleOffset, nullptr);
  const auto expected_scales = spec.trans_b ? source_scales
                                            : MakeGemmSnapshotTransposedData(source_scales, spec.k / spec.block_size, spec.n);
  for (size_t i = 0; i < expected_scales.size(); ++i) {
    EXPECT_FLOAT_EQ(block.floatScaleOffset[i].scale, expected_scales[i]);
    EXPECT_FLOAT_EQ(block.floatScaleOffset[i].offset, spec.unsigned_weight ? 8.0f : 0.0f);
  }
  const auto oriented_codes = spec.trans_b ? source_codes
                                           : MakeGemmSnapshotTransposedData(source_codes, spec.k, spec.n);
  std::vector<uint8_t> expected_bytes;
  expected_bytes.reserve(oriented_codes.size());
  for (const int8_t code : oriented_codes) {
    if (spec.unsigned_weight) {
      // UINT4 is centered at 8. The conversion flips the sign bit of each nibble in the expanded byte.
      expected_bytes.push_back(static_cast<uint8_t>(0x80 | ((code + 8) & 0x0f)));
    } else if (spec.weight_bits == 4) {
      // QNN's signed INT4 path stores the code in the low nibble without sign extension.
      expected_bytes.push_back(static_cast<uint8_t>(code) & 0x0f);
    } else {
      expected_bytes.push_back(static_cast<uint8_t>(code));
    }
  }
  AssertGemmNativeTensorData(wrapper, w, expected_bytes);
}

void AssertGemmQDQBlockNativeBias(const QnnModelWrapper& wrapper, const GemmGraph& graph,
                                  const std::vector<int32_t>& bias, float scale) {
  const auto fc = GetGemmGraphNodes(graph, "FullyConnected");
  ASSERT_EQ(fc.size(), 1u);
  std::vector<uint16_t> expected;
  for (const int32_t code : bias) expected.push_back(Ort::Float16_t(static_cast<float>(code) * scale).val);
  AssertGemmNativeTensorData(wrapper, GetGemmGraphInput(*fc[0], 2), expected);
}

void RunGemmQDQBlockSnapshot(const GemmBlockSpec& spec) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  // Obtain exact feed/initializer generation with the shared original model construction, including
  // the activation RNG draw before weight-scale initialization.
  ModelTestBuilder model;
  BuildGemmQDQBlockModel(spec)(model);
  std::vector<float> scales;
  std::vector<int32_t> bias_codes;
  std::vector<int8_t> weight_codes;
  const auto block_count = spec.k / spec.block_size;
  for (const auto& initializer : model.graph_->initializer()) {
    if (initializer.name() == "weight_scale") {
      scales.resize(spec.n * block_count);
      ASSERT_EQ(initializer.raw_data().size(), scales.size() * sizeof(float));
      std::memcpy(scales.data(), initializer.raw_data().data(), initializer.raw_data().size());
    } else if (initializer.name() == "bias_quant") {
      bias_codes.resize(spec.n);
      ASSERT_EQ(initializer.raw_data().size(), bias_codes.size() * sizeof(int32_t));
      std::memcpy(bias_codes.data(), initializer.raw_data().data(), initializer.raw_data().size());
    } else if (initializer.name() == "weight_quant") {
      const auto& raw = initializer.raw_data();
      weight_codes.resize(spec.k * spec.n);
      if (spec.weight_bits == 8) {
        ASSERT_EQ(raw.size(), weight_codes.size());
        std::memcpy(weight_codes.data(), raw.data(), raw.size());
      } else {
        ASSERT_EQ(raw.size(), (weight_codes.size() + 1u) / 2u);
        for (size_t i = 0; i < weight_codes.size(); ++i) {
          const auto nibble = (static_cast<uint8_t>(raw[i / 2]) >> ((i % 2) * 4)) & 0xf;
          weight_codes[i] = static_cast<int8_t>(nibble >= 8 && !spec.unsigned_weight ? nibble - 16 : nibble);
        }
      }
    }
  }
  ASSERT_EQ(scales.size(), static_cast<size_t>(spec.n * block_count));
  ASSERT_EQ(weight_codes.size(), static_cast<size_t>(spec.k * spec.n));
  const auto a_shape = spec.trans_a ? std::vector<int64_t>{spec.k, spec.m} : std::vector<int64_t>{spec.m, spec.k};
  const auto b_shape = spec.trans_b ? std::vector<int64_t>{spec.n, spec.k} : std::vector<int64_t>{spec.k, spec.n};
  const auto s_shape = spec.trans_b ? std::vector<int64_t>{spec.n, block_count}
                                    : std::vector<int64_t>{block_count, spec.n};
  const auto b_type = spec.weight_bits == 8  ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
                      : spec.unsigned_weight ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4
                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4;
  g_mock_init_reg.clear();
  const auto* s_vi = g_mock_init_reg.AddTensorFloat("weight_scale", s_shape, scales);
  if (spec.weight_bits == 8) {
    MakeGemmSnapshotInitializer("weight_quant", b_shape, b_type, weight_codes);
  } else if (spec.unsigned_weight) {
    g_mock_init_reg.AddTensorUint4As8bit("weight_quant", b_shape, std::vector<uint8_t>(weight_codes.begin(), weight_codes.end()));
  } else {
    g_mock_init_reg.AddTensorInt4As8bit("weight_quant", b_shape, weight_codes);
  }
  const float a_scale = 2.0f / 65534.0f;
  const float y_scale = 4.0f / 65534.0f;
  const float c_scale = a_scale * 0.03f;
  std::vector<OrtNodeUnitIODef> inputs{
      MakeGemmQDQSnapshotInput("A", a_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
                               QuantParams<uint16_t>{a_scale, 32767}),
      MakeMockQDQIODef("weight_quant", b_type, b_shape, s_vi)};
  if (spec.with_bias) {
    ASSERT_EQ(bias_codes.size(), static_cast<size_t>(spec.n));
    const std::vector<int64_t> c_shape{spec.n};
    MakeGemmSnapshotInitializer("bias_quant", c_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, bias_codes);
    inputs.push_back(MakeGemmQDQSnapshotInput("bias_quant", c_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                                              QuantParams<int32_t>{c_scale, 0}));
  }
  const auto out = MakeGemmQDQSnapshotInput("Y", {spec.m, spec.n}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
                                            QuantParams<uint16_t>{y_scale, 32767});
  OpBuilderTestContext fixture;
  auto htp = MakeGemmQDQBlockBackendContext(fixture);
  ASSERT_NE(htp, nullptr);
  SetupMockInitRegistryStubs(fixture);
  const auto& qnn_interface = htp->GetQnnInterface();
  auto wrapper = MakeGemmSnapshotWrapper(fixture, qnn_interface, htp->GetQnnBackendHandle(), htp->GetQnnContext(0), {"A"}, {});
  ASSERT_NE(wrapper, nullptr);
  auto unit = BuildGemmQDQBlockNodeUnit(inputs, out, spec);
  ASSERT_EQ(unit.Get().Inputs().size(), inputs.size());
  ASSERT_TRUE(unit.Get().Inputs()[1].quant_param.has_value());
  EXPECT_EQ(unit.Get().Inputs()[1].quant_param->axis, spec.trans_b ? 1 : 0);
  EXPECT_EQ(unit.Get().Inputs()[1].quant_param->block_size, spec.block_size);
  const auto* gemm = GetOpBuilder("Gemm");
  ASSERT_NE(gemm, nullptr);
  const auto status = gemm->AddToModelBuilder(*wrapper, unit, fixture.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE(AssertGemmBlockGraph(graph, spec, false));
  ASSERT_NO_FATAL_FAILURE(AssertGemmQDQBlockNativeWeight(*wrapper, graph, spec, scales, weight_codes));
  if (spec.with_bias) AssertGemmQDQBlockNativeBias(*wrapper, graph, bias_codes, c_scale);
  AssertSnapshotJson(*wrapper, ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

void RunGemmNativeMatMulSnapshot(const GemmNativeSpec& spec) {
  const auto shape = MakeGemmNativeShape(spec);
  const auto inputs = MakeGemmInputs(shape);
  g_mock_init_reg.clear();
  std::vector<OrtNodeUnitIODef> operands;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string name(1, static_cast<char>('A' + i));
    operands.push_back(MakeMockIODef(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, inputs[i].GetShape()));
    if (inputs[i].IsInitializer()) g_mock_init_reg.AddTensorFloat(name, inputs[i].GetShape(), inputs[i].GetRawData());
  }
  OpBuilderTestContext fixture;
  SetupMockInitRegistryStubs(fixture);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  ModelSettings settings{};
  settings.use_native_matmul = true;
  auto wrapper = MakeGemmSnapshotWrapper(fixture, htp.qnn_interface, htp.backend_handle, htp.context_handle, {"A"}, settings);
  ASSERT_NE(wrapper, nullptr);
  const auto out = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{4, 3});
  auto unit = MakeMockNodeUnit("Gemm", std::move(operands), {out}, "gemm", "", 13, 0,
                               MakeGemmSnapshotAttributes(spec.trans_a, spec.trans_b));
  const auto* gemm = GetOpBuilder("Gemm");
  ASSERT_NE(gemm, nullptr);
  const auto status = gemm->AddToModelBuilder(*wrapper, unit, fixture.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  const auto& graph = wrapper->GetQnnJSONGraph();
  ASSERT_NO_FATAL_FAILURE(AssertGemmNativeMatMulGraph(graph, spec));
  const auto mm = GetGemmGraphNodes(graph, "MatMul");
  ASSERT_EQ(mm.size(), 1u);
  AssertGemmNativeTensorData(*wrapper, GetGemmGraphInput(*mm[0], 1), inputs[1].GetRawData());
  AssertSnapshotJson(*wrapper, ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

}  // namespace

class QnnSnapshot_Gemm_OpBuilderTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Dynamic_A_Static_B_Dynamic_Bias_U8) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kDynamicBiasU8);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Dynamic_A_Dynamic_B_Dynamic_Bias_U16) {
  QNN_SKIP_TEST_ON_LINUX("Default Linux HTP rejects this U16 FullyConnected graph (6005); verify on supported non-Linux HTP");
  RunGemmQDQSnapshot<uint16_t, uint16_t>(kAllDynamicU16);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Broadcast_Bias_DynamicInputs) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kBroadcastDynamic);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Broadcast_Bias_DynamicA_StaticB_DynamicC) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kBroadcastStaticB);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Broadcast_Bias_DynamicA_StaticB_StaticC) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kBroadcastStaticBC);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Dynamic_A_Static_B_Dynamic_Bias_U16) {
  QNN_SKIP_TEST_ON_LINUX("Default Linux HTP rejects this U16 FullyConnected graph (6005); verify on supported non-Linux HTP");
  RunGemmQDQSnapshot<uint16_t, uint16_t>(kDynamicBiasU16);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Dynamic_A_Static_B_Dynamic_Bias_U16Act_U8Weight) {
  RunGemmQDQSnapshot<uint16_t, uint8_t>(kDynamicBiasU16U8);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Dynamic_A_B_Static_Bias) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kStaticBias);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_Static_B_And_Bias) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kStaticBC);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_ZeroBeta_Static_B_And_Bias_U8) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kZeroBeta);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_TransAB_Static_B_And_Bias_U8) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kTransABStaticU8);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_TransAB_Static_B_And_Bias_U16Act_U8Weight) {
  RunGemmQDQSnapshot<uint16_t, uint8_t>(kTransABStaticU16U8);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, Gemm_TransAB_Dynamic_B_And_Bias) {
  RunGemmQDQSnapshot<uint8_t, uint8_t>(kTransABDynamic);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int4_TransB0_NoBias) {
  RunGemmQDQBlockSnapshot(kBlockTransB);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int4_TransB1_NoBias) {
  RunGemmQDQBlockSnapshot(kBlockPretransposed);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int4_TransA1_TransB0) {
  RunGemmQDQBlockSnapshot(kBlockTransA);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int4_TransA1_TransB1) {
  RunGemmQDQBlockSnapshot(kBlockTransAAndB);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int4_TransB0_MultiBlock) {
  RunGemmQDQBlockSnapshot(kBlockMultiple);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int4_TransB0_WithBias) {
  RunGemmQDQBlockSnapshot(kBlockBias);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16Int8_TransB0_BlockSize4) {
  RunGemmQDQBlockSnapshot(kBlockInt8);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmBQ_U16UInt4_TransB0_NoBias) {
  RunGemmQDQBlockSnapshot(kBlockUint4);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmDisableFC_NoBias_TransB0) {
  RunGemmNativeMatMulSnapshot(kNativeDefault);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmDisableFC_NoBias_TransB1) {
  RunGemmNativeMatMulSnapshot(kNativeTransB);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmDisableFC_WithBias) {
  RunGemmNativeMatMulSnapshot(kNativeBias);
}

TEST_F(QnnSnapshot_Gemm_OpBuilderTest, GemmDisableFC_TransA1) {
  RunGemmNativeMatMulSnapshot(kNativeTransA);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
