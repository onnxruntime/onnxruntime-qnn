// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

struct DftValidatedNode {
  std::string type;
  std::map<std::string, uint32_t> scalars;
  std::vector<uint32_t> output_shape;
  std::vector<uint32_t> permutation;
  std::vector<float> window;
  std::vector<float> inverse_scale;
  std::vector<int32_t> gather_indices;
  std::vector<uint8_t> keep_components;
};

static std::vector<DftValidatedNode> g_dft_validated_nodes;
static std::string g_dft_rejected_op;
static size_t g_dft_null_initializer_queries = 0;

static Qnn_ErrorHandle_t CaptureDftValidation(Qnn_BackendHandle_t, Qnn_OpConfig_t config) {
  DftValidatedNode node;
  node.type = config.v1.typeName;
  if (config.v1.numOfOutputs != 0) {
    const auto& tensor = config.v1.outputTensors[0];
    const auto* dims = qnn::GetQnnTensorDims(tensor);
    node.output_shape.assign(dims, dims + qnn::GetQnnTensorRank(tensor));
  }
  for (uint32_t i = 0; i < config.v1.numOfParams; ++i) {
    const auto& parameter = config.v1.params[i];
    if (parameter.paramType == QNN_PARAMTYPE_SCALAR) {
      node.scalars.emplace(parameter.name, parameter.scalarParam.dataType == QNN_DATATYPE_BOOL_8
                                               ? parameter.scalarParam.bool8Value
                                               : parameter.scalarParam.uint32Value);
    } else if (node.type == QNN_OP_TRANSPOSE) {
      const auto& buffer = qnn::GetQnnTensorClientBuf(parameter.tensorParam);
      if (buffer.data != nullptr && buffer.dataSize % sizeof(uint32_t) == 0) {
        node.permutation.resize(buffer.dataSize / sizeof(uint32_t));
        std::memcpy(node.permutation.data(), buffer.data, buffer.dataSize);
      }
    }
  }
  if (node.type == QNN_OP_ELEMENT_WISE_SELECT && config.v1.numOfInputs > 0) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(config.v1.inputTensors[0]);
    if (buffer.data != nullptr) {
      const auto* data = static_cast<const uint8_t*>(buffer.data);
      node.keep_components.assign(data, data + buffer.dataSize);
    }
  } else if (node.type == QNN_OP_GATHER && config.v1.numOfInputs > 1) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(config.v1.inputTensors[1]);
    if (buffer.data != nullptr && buffer.dataSize % sizeof(int32_t) == 0) {
      node.gather_indices.resize(buffer.dataSize / sizeof(int32_t));
      std::memcpy(node.gather_indices.data(), buffer.data, buffer.dataSize);
    }
  } else if (node.type == QNN_OP_STFT && config.v1.numOfInputs > 1) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(config.v1.inputTensors[1]);
    if (buffer.data != nullptr && buffer.dataSize % sizeof(float) == 0) {
      node.window.resize(buffer.dataSize / sizeof(float));
      std::memcpy(node.window.data(), buffer.data, buffer.dataSize);
    }
  } else if (node.type == QNN_OP_ELEMENT_WISE_MULTIPLY && config.v1.numOfInputs > 1) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(config.v1.inputTensors[1]);
    if (buffer.data != nullptr && buffer.dataSize % sizeof(float) == 0) {
      node.inverse_scale.resize(buffer.dataSize / sizeof(float));
      std::memcpy(node.inverse_scale.data(), buffer.data, buffer.dataSize);
    }
  }
  g_dft_validated_nodes.push_back(std::move(node));
  return g_dft_validated_nodes.back().type == g_dft_rejected_op
             ? static_cast<Qnn_ErrorHandle_t>(1)
             : QNN_SUCCESS;
}

class QnnUnit_DftOpBuilderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_mock_init_reg.clear();
    g_dft_validated_nodes.clear();
    g_dft_rejected_op.clear();
    g_dft_null_initializer_queries = 0;
    OrtApi adjacency_api{};
    InstallFakeGraphApiStubs(adjacency_api);
    context_.stub_ort_api.ValueInfo_GetValueProducer = adjacency_api.ValueInfo_GetValueProducer;
    SetupMockInitRegistryStubs(context_);
    context_.stub_ort_api.GetValueInfoTypeInfo = [](const OrtValueInfo* value_info,
                                                    const OrtTypeInfo** info) noexcept -> OrtStatus* {
      if (value_info == nullptr) {
        ++g_dft_null_initializer_queries;
        return Ort::Status("Unexpected null DFT initializer", ORT_FAIL).release();
      }
      return StubMockGetValueInfoTypeInfo(value_info, info);
    };
    context_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo* value_info, OrtExternalInitializerInfo** info) noexcept -> OrtStatus* {
      if (value_info == nullptr) {
        ++g_dft_null_initializer_queries;
        return Ort::Status("Unexpected null DFT initializer", ORT_FAIL).release();
      }
      return StubMockValueInfoGetExternal(value_info, info);
    };
    context_.qnn_interface.backendValidateOpConfig = CaptureDftValidation;
    context_.qnn_validator_interface.backendValidateOpConfig = CaptureDftValidation;
    inputs_ = {MakeMockIODef("signal", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 8, 1}),
               MakeMockIODef("dft_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{}),
               MakeMockIODef("axis", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{})};
    outputs_ = {MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 8, 2})};
    SetScalar(1, 8);
    SetScalar(2, -2);
  }

  void SetScalar(size_t index, int64_t value,
                 ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    inputs_[index].type = type;
    MockInitSpec spec;
    spec.elem_type = type;
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
      const auto scalar = static_cast<int32_t>(value);
      spec.raw_bytes.resize(sizeof(scalar));
      std::memcpy(spec.raw_bytes.data(), &scalar, sizeof(scalar));
    } else {
      spec.raw_bytes.resize(sizeof(value));
      std::memcpy(spec.raw_bytes.data(), &value, sizeof(value));
    }
    const auto existing = g_mock_init_reg.name_to_vi.find(inputs_[index].name);
    if (existing == g_mock_init_reg.name_to_vi.end()) {
      g_mock_init_reg.Add(inputs_[index].name, std::move(spec));
    } else {
      g_mock_init_reg.vi_to_spec.at(existing->second) = std::move(spec);
    }
  }

  MockInitSpec& ScalarSpec(size_t index) {
    return g_mock_init_reg.vi_to_spec.at(g_mock_init_reg.name_to_vi.at(inputs_[index].name));
  }

  void MakeDynamic(size_t index) {
    const auto* value_info = g_mock_init_reg.name_to_vi.at(inputs_[index].name);
    auto& initializers = g_mock_init_reg.vi_array;
    initializers.erase(std::remove(initializers.begin(), initializers.end(), value_info), initializers.end());
    g_mock_init_reg.name_to_vi.erase(inputs_[index].name);
  }

  Ort::Status Run(bool validate = false, qnn::QnnBackendType backend = qnn::QnnBackendType::HTP,
                  bool qdq = false) {
    wrapper_ = context_.CreateWrapper(qnn::ModelSettings{}, backend);
    return Build(validate, qdq, false);
  }

  // Builds on the existing wrapper_. IsOpSupported is the capability path that owns the rollback guard.
  Ort::Status Build(bool validate, bool qdq, bool is_op_supported) {
    const auto* builder = qnn::GetOpBuilder("DFT");
    if (builder == nullptr) return Ort::Status("DFT builder not registered", ORT_FAIL);
    OrtErrorCode error_code = ORT_OK;
    std::string message;
    {
      auto node = qdq ? MakeMockQDQNodeUnit("DFT", inputs_, outputs_, "dft_contract", "", opset_, 0, attrs_)
                      : MakeMockNodeUnit("DFT", inputs_, outputs_, "dft_contract", "", opset_, 0, attrs_);
      const auto status = is_op_supported
                              ? builder->IsOpSupported(*wrapper_, node, context_.ort_logger)
                              : builder->AddToModelBuilder(*wrapper_, node, context_.ort_logger, validate);
      if (status.IsOK()) return Ort::Status();
      // Release the fake API status while its owning mock node is still alive.
      error_code = status.GetErrorCode();
      message = status.GetErrorMessage();
    }
    return Ort::Status(message.c_str(), error_code);
  }

  void ExpectRejected(bool validate = false) {
    Ort::Status status;
    ASSERT_NO_THROW(status = Run(validate));
    EXPECT_FALSE(status.IsOK()) << "DFT accepted an unsupported contract";
  }

  // Fresh HTP wrapper holding one pre-existing tensor that capability checks must leave untouched.
  void PrepareWrapperWithExistingTensor() {
    wrapper_ = context_.CreateWrapper(qnn::ModelSettings{}, qnn::QnnBackendType::HTP);
    ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper("existing", QNN_TENSOR_TYPE_NATIVE,
                                                                 QNN_DATATYPE_FLOAT_32, qnn::QnnQuantParamsWrapper(),
                                                                 std::vector<uint32_t>{4})));
  }

  std::set<std::string> TensorNames() const {
    std::set<std::string> names;
    for (const auto& entry : wrapper_->GetModelTensorsMap()) {
      names.insert(entry.first);
    }
    return names;
  }

  size_t CountValidated(const std::string& type) const {
    return static_cast<size_t>(std::count_if(g_dft_validated_nodes.begin(), g_dft_validated_nodes.end(),
                                             [&type](const auto& node) { return node.type == type; }));
  }

  OpBuilderTestContext context_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<OrtNodeUnitIODef> inputs_;
  std::vector<OrtNodeUnitIODef> outputs_;
  std::vector<FakeOpAttr> attrs_;
  int opset_ = 20;
};

TEST_F(QnnUnit_DftOpBuilderTest, AcceptsInt32AndInt64Length) {
  for (const auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64}) {
    SCOPED_TRACE(type);
    SetScalar(1, 8, type);
    const auto status = Run();
    EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, AcceptsOmittedLengthWithExplicitAxis) {
  inputs_[1] = MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED);
  const auto status = Run();
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST_F(QnnUnit_DftOpBuilderTest, AcceptsOpset17RankTwoAxisZero) {
  opset_ = 17;
  inputs_.resize(1);
  inputs_[0].shape = std::vector<int64_t>{8, 2};
  outputs_[0].shape = std::vector<int64_t>{8, 2};
  attrs_ = {FakeOpAttr::MakeInt64("axis", 0)};
  const auto status = Run();
  EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsDynamicControlsBeforeNullInitializerUnpack) {
  for (const size_t index : {1u, 2u}) {
    SCOPED_TRACE(index);
    MakeDynamic(index);
    for (const bool validation : {false, true}) {
      const auto status = Run(validation);
      ASSERT_FALSE(status.IsOK());
      const std::string expected = "DFT " + inputs_[index].name + " must be a constant initializer";
      EXPECT_NE(std::string(status.GetErrorMessage()).find(expected), std::string::npos)
          << status.GetErrorMessage();
      EXPECT_EQ(g_dft_null_initializer_queries, 0u);
      EXPECT_TRUE(g_dft_validated_nodes.empty());
    }
    SetScalar(index, index == 1 ? 8 : -2);
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsNonScalarControlsIncludingOneElementVectors) {
  for (const size_t index : {1u, 2u}) {
    for (const int64_t count : {0, 1, 2}) {
      SCOPED_TRACE(index);
      SCOPED_TRACE(count);
      ScalarSpec(index).dims = {count};
      ScalarSpec(index).raw_bytes.resize(static_cast<size_t>(count) * sizeof(int64_t));
      inputs_[index].shape = std::vector<int64_t>{count};
      ExpectRejected();
    }
    inputs_[index].shape = std::vector<int64_t>{};
    SetScalar(index, index == 1 ? 8 : -2);
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsInitializerByteCountMismatch) {
  for (const size_t index : {1u, 2u}) {
    SCOPED_TRACE(index);
    // The node says scalar but the actual initializer contains two elements.
    ScalarSpec(index).dims = {2};
    ScalarSpec(index).raw_bytes.resize(2 * sizeof(int64_t));
    ExpectRejected();
    SetScalar(index, index == 1 ? 8 : -2);
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsWrongControlTypes) {
  for (const auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,
                          ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL}) {
    SCOPED_TRACE(type);
    SetScalar(1, 8, type);
    ExpectRejected();
  }
  SetScalar(1, 8);
  SetScalar(2, -2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  ExpectRejected();
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsNonPositiveAndOverflowingLength) {
  for (const auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64}) {
    for (const int64_t value : std::vector<int64_t>{-1, 0, 4294967296LL, 4294967304LL,
                                                    std::numeric_limits<int64_t>::max()}) {
      if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 && value > std::numeric_limits<int32_t>::max()) continue;
      SCOPED_TRACE(type);
      SCOPED_TRACE(value);
      SetScalar(1, value, type);
      ExpectRejected();
    }
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsInvalidAxesInBothSchemas) {
  for (const int64_t axis : std::vector<int64_t>{-4, -1, 2, 3, std::numeric_limits<int64_t>::min()}) {
    SCOPED_TRACE(axis);
    SetScalar(2, axis);
    ExpectRejected();
  }
  opset_ = 17;
  inputs_.resize(1);
  for (const int64_t axis : {-4, -1, 2, 3}) {
    SCOPED_TRACE(axis);
    attrs_ = {FakeOpAttr::MakeInt64("axis", axis)};
    ExpectRejected();
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsInvalidBooleanAttributes) {
  for (const std::string name : {"inverse", "onesided"}) {
    for (const int64_t value : {-1, 2}) {
      SCOPED_TRACE(name);
      SCOPED_TRACE(value);
      attrs_ = {FakeOpAttr::MakeInt64(name, value)};
      ExpectRejected();
    }
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsRealInverseOnesidedAndComplexForwardOnesided) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  outputs_[0].shape = std::vector<int64_t>{2, 8, 1};
  ExpectRejected();
  attrs_ = {FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 8, 2};
  outputs_[0].shape = std::vector<int64_t>{2, 5, 2};
  ExpectRejected();
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsInvalidOrUnknownSignalShape) {
  for (const auto& shape : std::vector<std::vector<int64_t>>{
           {8}, {2, 8, 0}, {2, 8, 3}, {2, -1, 1}, {0, 8, 1}, {4294967296LL, 8, 1}, {4294967295LL, 4294967295LL, 8, 1}}) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    inputs_[0].shape = shape;
    ExpectRejected();
  }
  inputs_[0].shape = std::nullopt;
  ExpectRejected();
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsOutputShapeMismatch) {
  for (const auto& shape : std::vector<std::vector<int64_t>>{{2, 7, 2}, {3, 8, 2}, {2, 8, 1}, {2, 1, 8, 2}}) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    outputs_[0].shape = shape;
    ExpectRejected();
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsUnsupportedSignalTypes) {
  for (const auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
                          ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE}) {
    SCOPED_TRACE(type);
    inputs_[0].type = type;
    outputs_[0].type = type;
    ExpectRejected();
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsUnsupportedBackends) {
  for (const auto backend : {qnn::QnnBackendType::CPU, qnn::QnnBackendType::GPU,
                             qnn::QnnBackendType::SERIALIZER}) {
    SCOPED_TRACE(static_cast<int>(backend));
    const auto status = Run(false, backend);
    EXPECT_FALSE(status.IsOK());
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RejectsQDQNodeUnit) {
  const auto* scale = g_mock_init_reg.AddScalarFloat("scale", 0.025f);
  const auto* zero_point = g_mock_init_reg.AddScalarUint8("zero_point", 128);
  inputs_[0] = MakeMockQDQIODef("signal", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                std::vector<int64_t>{2, 8, 1}, scale, zero_point);
  const auto status = Run(false, qnn::QnnBackendType::HTP, true);
  EXPECT_FALSE(status.IsOK());
  EXPECT_TRUE(g_dft_validated_nodes.empty());
}

TEST_F(QnnUnit_DftOpBuilderTest, ValidatesRealStftExactLengthAndRectangularWindow) {
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(CountValidated(QNN_OP_STFT), 1u);
  for (const auto& node : g_dft_validated_nodes) {
    if (node.type != QNN_OP_STFT) continue;
    EXPECT_EQ(node.scalars.at(QNN_OP_STFT_PARAM_FRAME_LENGTH), 8u);
    EXPECT_EQ(node.scalars.at(QNN_OP_STFT_PARAM_FRAME_STEP), 8u);
    EXPECT_EQ(node.scalars.at(QNN_OP_STFT_PARAM_ONESIDED), 0u);
    EXPECT_EQ(node.output_shape, (std::vector<uint32_t>{2, 1, 8, 2}));
    EXPECT_EQ(node.window, std::vector<float>(8, 1.0f));
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, ComplexUsesTwoRealStfts) {
  inputs_[0].shape = std::vector<int64_t>{2, 8, 2};
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(CountValidated(QNN_OP_STFT), 2u);
}

TEST_F(QnnUnit_DftOpBuilderTest, InverseNormalizationIncludesRealInputConjugation) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1)};
  for (const int64_t components : {1, 2}) {
    SCOPED_TRACE(components);
    g_dft_validated_nodes.clear();
    inputs_[0].shape = std::vector<int64_t>{2, 8, components};
    const auto status = Run(true);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_EQ(CountValidated(QNN_OP_ELEMENT_WISE_MULTIPLY), 1u);
    for (const auto& node : g_dft_validated_nodes) {
      if (node.type != QNN_OP_ELEMENT_WISE_MULTIPLY) continue;
      EXPECT_EQ(node.inverse_scale, components == 1 ? (std::vector<float>{0.125f, -0.125f})
                                                    : (std::vector<float>{0.125f}));
    }
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, LengthOneBypassesStftForRealAndComplex) {
  SetScalar(1, 1);
  outputs_[0].shape = std::vector<int64_t>{2, 1, 2};
  for (const int64_t components : {1, 2}) {
    SCOPED_TRACE(components);
    g_dft_validated_nodes.clear();
    inputs_[0].shape = std::vector<int64_t>{2, 8, components};
    const auto status = Run(true);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_EQ(CountValidated(QNN_OP_STFT), 0u);
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, RestoresAxisZeroPermutation) {
  inputs_[0].shape = std::vector<int64_t>{8, 2, 3, 1};
  outputs_[0].shape = std::vector<int64_t>{8, 2, 3, 2};
  SetScalar(2, 0);
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  std::vector<std::vector<uint32_t>> permutations;
  for (const auto& node : g_dft_validated_nodes) {
    if (node.type == QNN_OP_TRANSPOSE) permutations.push_back(node.permutation);
  }
  EXPECT_EQ(permutations, (std::vector<std::vector<uint32_t>>{{1, 2, 0, 3}, {2, 0, 1, 3}}));
}

TEST_F(QnnUnit_DftOpBuilderTest, PropagatesBackendStftRejection) {
  g_dft_rejected_op = QNN_OP_STFT;
  const auto status = Run(true);
  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(CountValidated(QNN_OP_STFT), 1u);
}

TEST_F(QnnUnit_DftOpBuilderTest, PropagatesBackendTransposeRejection) {
  inputs_[0].shape = std::vector<int64_t>{8, 2, 3, 1};
  outputs_[0].shape = std::vector<int64_t>{8, 2, 3, 2};
  SetScalar(2, 0);
  g_dft_rejected_op = QNN_OP_TRANSPOSE;
  const auto status = Run(true);
  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(CountValidated(QNN_OP_TRANSPOSE), 1u);
  EXPECT_EQ(CountValidated(QNN_OP_STFT), 0u);
}

TEST_F(QnnUnit_DftOpBuilderTest, IsOpSupportedRollsBackRejectedDecomposition) {
  // Axis 0 makes Transpose the first validated op (immediate failure); STFT fails after intermediates exist.
  inputs_[0].shape = std::vector<int64_t>{8, 2, 3, 1};
  outputs_[0].shape = std::vector<int64_t>{8, 2, 3, 2};
  SetScalar(2, 0);
  for (const std::string rejected_op : {QNN_OP_TRANSPOSE, QNN_OP_STFT}) {
    SCOPED_TRACE(rejected_op);
    PrepareWrapperWithExistingTensor();
    const auto before = TensorNames();
    g_dft_validated_nodes.clear();
    g_dft_rejected_op = rejected_op;

    EXPECT_FALSE(Build(true, false, true).IsOK());
    EXPECT_EQ(CountValidated(rejected_op), 1u);
    EXPECT_EQ(TensorNames(), before) << "Rejected DFT left generated tensor wrappers behind";
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("existing").GetTensorDims(), (std::vector<uint32_t>{4}));
  }
}

TEST_F(QnnUnit_DftOpBuilderTest, IsOpSupportedCommitsAcceptedDecomposition) {
  PrepareWrapperWithExistingTensor();
  const auto before = TensorNames();

  ASSERT_TRUE(Build(true, false, true).IsOK());
  const auto after = TensorNames();
  EXPECT_TRUE(std::includes(after.begin(), after.end(), before.begin(), before.end()));
  EXPECT_GT(after.size(), before.size()) << "Accepted DFT did not commit its generated tensor wrappers";
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("existing").GetTensorDims(), (std::vector<uint32_t>{4}));
}

TEST_F(QnnUnit_DftOpBuilderTest, IrfftDefaultLengthAndRealOutput) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 5, 2};
  inputs_[1] = MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED);
  outputs_[0].shape = std::vector<int64_t>{2, 8, 1};
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(CountValidated(QNN_OP_STFT), 2u);
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("output").GetTensorDims(), (std::vector<uint32_t>{2, 8, 1}));
}

TEST_F(QnnUnit_DftOpBuilderTest, IrfftGatherIndicesAndConjugationMask) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 5, 2};
  outputs_[0].shape = std::vector<int64_t>{2, 8, 1};
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(CountValidated(QNN_OP_GATHER), 1u);
  bool found_mask = false;
  bool found_selection = false;
  for (const auto& node : g_dft_validated_nodes) {
    if (node.type == QNN_OP_GATHER) {
      EXPECT_EQ(node.gather_indices, (std::vector<int32_t>{0, 1, 2, 3, 4, 3, 2, 1}));
      EXPECT_EQ(node.output_shape, (std::vector<uint32_t>{2, 8, 2}));
    }
    if (node.type == QNN_OP_ELEMENT_WISE_MULTIPLY && node.inverse_scale.size() == 16) {
      found_mask = true;
      EXPECT_EQ(node.inverse_scale,
                (std::vector<float>{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1}));
    }
    if (node.type == QNN_OP_ELEMENT_WISE_SELECT) {
      found_selection = true;
      EXPECT_EQ(node.keep_components,
                (std::vector<uint8_t>{1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1}));
    }
  }
  EXPECT_TRUE(found_mask);
  EXPECT_TRUE(found_selection);
}

TEST_F(QnnUnit_DftOpBuilderTest, IrfftOddLengthRetainsLastBinImaginaryComponent) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 4, 2};
  SetScalar(1, 7);
  outputs_[0].shape = std::vector<int64_t>{2, 7, 1};
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  bool found_mask = false;
  bool found_selection = false;
  for (const auto& node : g_dft_validated_nodes) {
    if (node.type == QNN_OP_GATHER) {
      EXPECT_EQ(node.gather_indices, (std::vector<int32_t>{0, 1, 2, 3, 3, 2, 1}));
    }
    if (node.type == QNN_OP_ELEMENT_WISE_MULTIPLY && node.inverse_scale.size() == 14) {
      found_mask = true;
      EXPECT_EQ(node.inverse_scale, (std::vector<float>{1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1}));
    }
    if (node.type == QNN_OP_ELEMENT_WISE_SELECT) {
      found_selection = true;
      EXPECT_EQ(node.keep_components, (std::vector<uint8_t>{1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}));
    }
  }
  EXPECT_TRUE(found_mask);
  EXPECT_TRUE(found_selection);
}

TEST_F(QnnUnit_DftOpBuilderTest, IrfftLengthOneBypassesGatherAndStft) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 1, 2};
  SetScalar(1, 1);
  outputs_[0].shape = std::vector<int64_t>{2, 1, 1};
  const auto status = Run(true);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(CountValidated(QNN_OP_GATHER), 0u);
  EXPECT_EQ(CountValidated(QNN_OP_STFT), 0u);
}

TEST_F(QnnUnit_DftOpBuilderTest, IrfftRejectsZeroDefaultLengthAndComplexOutputShape) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 1, 2};
  inputs_[1] = MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED);
  outputs_[0].shape = std::vector<int64_t>{2, 1, 1};
  ExpectRejected();
  inputs_[0].shape = std::vector<int64_t>{2, 5, 2};
  outputs_[0].shape = std::vector<int64_t>{2, 8, 2};
  ExpectRejected();
}

TEST_F(QnnUnit_DftOpBuilderTest, IrfftPropagatesBackendGatherRejection) {
  attrs_ = {FakeOpAttr::MakeInt64("inverse", 1), FakeOpAttr::MakeInt64("onesided", 1)};
  inputs_[0].shape = std::vector<int64_t>{2, 5, 2};
  outputs_[0].shape = std::vector<int64_t>{2, 8, 1};
  g_dft_rejected_op = QNN_OP_GATHER;
  const auto status = Run(true);
  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(CountValidated(QNN_OP_GATHER), 1u);
  EXPECT_EQ(CountValidated(QNN_OP_STFT), 0u);
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
