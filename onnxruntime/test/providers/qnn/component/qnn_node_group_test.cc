// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Shared infrastructure for node-group tests. Each test or derived fixture
// supplies its own graph, model settings, and backend callbacks.
class QnnUnit_NodeGroupTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InstallFakeGraphApiStubs(ctx_.stub_ort_api);
    api_guard_ = std::make_unique<OrtGlobalApiOverride>(&ctx_.stub_ort_api);
    backend_ = std::make_unique<StubBackendManager>(ctx_.MakeApiPtrs(), logger_);
  }

  // These dependencies outlive graph/model objects owned by derived fixtures.
  OrtApiStubContext ctx_;
  std::unique_ptr<OrtGlobalApiOverride> api_guard_;
  Ort::Logger logger_{MakeNullLogger()};
  std::unique_ptr<StubBackendManager> backend_;
};

constexpr std::array<int64_t, 6> kTransposePerm{0, 1, 2, 4, 3, 5};

struct TransposeValidationMetadata {
  std::string param_name;
  std::vector<uint32_t> param_dims;
  std::vector<uint32_t> perm;
  std::vector<uint32_t> output_dims;
};

struct FusionValidationState {
  bool reject_transpose = false;
  bool reject_first_transpose = false;
  std::vector<std::string> op_types;
  std::vector<uint32_t> transpose_perm;
  std::vector<TransposeValidationMetadata> transposes;
};

FusionValidationState fusion_validation_state;

Qnn_ErrorHandle_t ValidateFusionOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = fusion_validation_state;
  state.op_types.emplace_back(op_config.v1.typeName);
  if (state.op_types.back() == QNN_OP_TRANSPOSE) {
    EXPECT_EQ(op_config.v1.numOfParams, 1u);
    if (op_config.v1.numOfParams != 1) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    const auto& param = op_config.v1.params[0];
    EXPECT_EQ(param.paramType, QNN_PARAMTYPE_TENSOR);
    if (param.paramType != QNN_PARAMTYPE_TENSOR) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    const auto& buffer = qnn::GetQnnTensorClientBuf(param.tensorParam);
    EXPECT_NE(buffer.data, nullptr);
    EXPECT_EQ(buffer.dataSize % sizeof(uint32_t), 0u);
    if (buffer.data == nullptr || buffer.dataSize % sizeof(uint32_t) != 0) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    state.transpose_perm.resize(buffer.dataSize / sizeof(uint32_t));
    std::memcpy(state.transpose_perm.data(), buffer.data, buffer.dataSize);
    EXPECT_EQ(op_config.v1.numOfOutputs, 1u);
    if (op_config.v1.numOfOutputs != 1) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    const auto& output = op_config.v1.outputTensors[0];
    const auto* param_dims = qnn::GetQnnTensorDims(param.tensorParam);
    const auto* output_dims = qnn::GetQnnTensorDims(output);
    state.transposes.push_back({qnn::GetQnnTensorName(param.tensorParam),
                                {param_dims, param_dims + qnn::GetQnnTensorRank(param.tensorParam)},
                                state.transpose_perm,
                                {output_dims, output_dims + qnn::GetQnnTensorRank(output)}});
    if (state.reject_transpose || (state.reject_first_transpose && state.transposes.size() == 1)) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
  }
  return QNN_SUCCESS;
}

struct FusionValidationCase {
  bool reject_on_backend;
  bool reject_on_affinity;
  const char* name;
  bool accept_later_candidate = false;
};

class QnnUnit_NodeGroupFusionValidationTest : public QnnUnit_NodeGroupTest,
                                              public ::testing::WithParamInterface<FusionValidationCase> {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeValueInfo*>(vi)->name;
      *out = name == "shape1" || name == "shape2";
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    // This graph has one attribute: the rank-6 transpose permutation.
    ctx_.stub_ort_api.ReadOpAttr = [](const OrtOpAttr*, OrtOpAttrType type, void* buffer,
                                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
      if (type != OrtOpAttrType::ORT_OP_ATTR_INTS) {
        return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Expected an integer-array attribute");
      }
      *out_size = sizeof(kTransposePerm);
      if (buffer != nullptr) {
        if (buffer_size < *out_size) {
          return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Attribute buffer is too small");
        }
        std::memcpy(buffer, kTransposePerm.data(), *out_size);
      }
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateFusionOp;
    fusion_validation_state = {};

    perm_attr_.name = "perm";
    perm_attr_.type = OrtOpAttrType::ORT_OP_ATTR_INTS;
    x_.consumers = {&graph_.nodes[0]};
    r1_.producer = &graph_.nodes[0];
    r1_.consumers = {&graph_.nodes[1]};
    t_.producer = &graph_.nodes[1];
    t_.consumers = {&graph_.nodes[2]};
    y_.producer = &graph_.nodes[2];

    inputs_.names = {"x"};
    inputs_.indices = {{"x", 0}};
    outputs_.names = {"y"};
    outputs_.indices = {{"y", 0}};
  }

  // Called after each test configures its graph, validation failures, and affinity.
  void InitializeFusionModel() {
    for (const auto& node : graph_.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
        "preexisting", QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_32,
        qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1})));
  }

  void CheckStandaloneTransposeRegistrations() {
    // Normal Transpose construction must register the original rank-6 tensors
    // and permutation under the names used by the rejected rank-5 fusion.
    ASSERT_TRUE(groups_[1]->AddToModelBuilder(*wrapper_, logger_).IsOK());
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), (std::vector<uint32_t>{1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDims(), (std::vector<uint32_t>{1, 2, 3, 5, 4, 6}));
    qnn::QnnParamWrapper perm_key(1, "transpose", QNN_OP_TRANSPOSE_PARAM_PERM,
                                  std::vector<uint32_t>{6}, std::vector<uint32_t>{0, 1, 2, 4, 3, 5});
    fusion_validation_state.reject_transpose = false;
    ASSERT_TRUE(wrapper_->CreateQnnNode("check_fallback", QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_TRANSPOSE,
                                        {"r1"}, {"t"}, {perm_key.GetParamTensorName()}, /*do_op_validation=*/true));
    EXPECT_EQ(fusion_validation_state.transpose_perm, (std::vector<uint32_t>{0, 1, 2, 4, 3, 5}));
  }

  // Rank6ToRank5Fusion drops the leading unit dimension from r1 and t.
  // The shape/permutation deliberately do not match SpaceToDepth or ChannelShuffle.
  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3, 4, 5, 6}};
  FakeValueInfo r1_{"r1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, 3, 4, 5, 6}};
  FakeValueInfo t_{"t", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, 3, 5, 4, 6}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3, 5, 4, 6}};
  FakeValueInfo shape1_{"shape1", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {6}};
  FakeValueInfo shape2_{"shape2", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {5}};
  FakeOpAttr perm_attr_;
  FakeGraph graph_{{
                       {"reshape1", "Reshape", "", 13, {&x_, &shape1_}, {&r1_}, {}, 0},
                       {"transpose", "Transpose", "", 13, {&r1_}, {&t_}, {{"perm", &perm_attr_}}, 1},
                       {"reshape2", "Reshape", "", 13, {&t_, &shape2_}, {&y_}, {}, 2},
                   },
                   {&x_},
                   {&y_},
                   {&shape1_, &shape2_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

TEST_P(QnnUnit_NodeGroupFusionValidationTest, GetQnnNodeGroups_ValidationRegistrationsFollowAcceptance) {
  const auto& test_case = GetParam();
  fusion_validation_state.reject_transpose = test_case.reject_on_backend;
  fusion_validation_state.reject_first_transpose = test_case.accept_later_candidate;
  if (test_case.reject_on_affinity) {
    settings_.op_affinity.SeedDefaultIfAbsent("Transpose", qnn::QnnBackendType::CPU);
  }
  if (test_case.accept_later_candidate) {
    // Moving the unit dimension makes ReshapeTransposeFusion a later match.
    x_.shape = {2, 1, 3, 4, 5, 6};
    // Rank6ToRank5Fusion keys its perm by node name; ReshapeTransposeFusion
    // keys it by output name. Use "t" for both so their parameter names collide.
    graph_.nodes[1].name = "t";
  }
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());
  EXPECT_TRUE(wrapper_->IsQnnTensorWrapperExist("preexisting"));

  if (test_case.accept_later_candidate) {
    // Both candidates start at reshape1 in the same TryQnnFusions invocation.
    EXPECT_EQ(fusion_validation_state.op_types,
              (std::vector<std::string>{QNN_OP_RESHAPE, QNN_OP_TRANSPOSE, QNN_OP_TRANSPOSE}));
    ASSERT_EQ(groups_.size(), 2u);
    EXPECT_EQ(groups_[0]->Type(), "ReshapeTransposeFusion");
    ASSERT_EQ(groups_[0]->GetNodeUnits().size(), 2u);
    EXPECT_EQ(groups_[0]->GetNodeUnits()[0], node_units_[0].get());
    EXPECT_EQ(groups_[0]->GetNodeUnits()[1], node_units_[1].get());
    EXPECT_EQ(groups_[1]->Type(), "OrtNodeUnit");
    EXPECT_EQ(groups_[1]->GetTargetNodeUnit(), node_units_[2].get());

    qnn::QnnParamWrapper perm_key(1, "t", QNN_OP_TRANSPOSE_PARAM_PERM,
                                  std::vector<uint32_t>{6}, std::vector<uint32_t>{1, 0, 2, 4, 3, 5});
    ASSERT_EQ(fusion_validation_state.transposes.size(), 2u);
    const auto& rejected = fusion_validation_state.transposes[0];
    const auto& accepted = fusion_validation_state.transposes[1];
    EXPECT_EQ(rejected.param_name, perm_key.GetParamTensorName());
    EXPECT_EQ(accepted.param_name, rejected.param_name);
    EXPECT_EQ(rejected.param_dims, (std::vector<uint32_t>{5}));
    EXPECT_EQ(accepted.param_dims, (std::vector<uint32_t>{6}));
    EXPECT_EQ(rejected.perm, (std::vector<uint32_t>{0, 1, 3, 2, 4}));
    EXPECT_EQ(accepted.perm, (std::vector<uint32_t>{1, 0, 2, 4, 3, 5}));
    EXPECT_EQ(rejected.output_dims, (std::vector<uint32_t>{2, 3, 5, 4, 6}));
    EXPECT_EQ(accepted.output_dims, (std::vector<uint32_t>{1, 2, 3, 5, 4, 6}));

    // Only the accepted candidate's x/t tensors and the preexisting tensor remain.
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 3u);
    EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("r1"));
    EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("y"));
    ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("x"));
    ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("t"));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("x").GetTensorDims(), (std::vector<uint32_t>{2, 1, 3, 4, 5, 6}));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDims(), (std::vector<uint32_t>{1, 2, 3, 5, 4, 6}));

    // Read the committed parameter through node validation after dispatch returns.
    ASSERT_TRUE(wrapper_->CreateQnnNode("check_accepted", QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_TRANSPOSE,
                                        {"x"}, {"t"}, {perm_key.GetParamTensorName()}, /*do_op_validation=*/true));
    EXPECT_EQ(fusion_validation_state.transposes.back().param_dims, (std::vector<uint32_t>{6}));
    EXPECT_EQ(fusion_validation_state.transpose_perm, (std::vector<uint32_t>{1, 0, 2, 4, 3, 5}));
    return;
  }

  const std::vector<std::string> expected_ops = test_case.reject_on_backend
                                                    ? std::vector<std::string>{QNN_OP_RESHAPE, QNN_OP_TRANSPOSE}
                                                    : std::vector<std::string>{QNN_OP_RESHAPE, QNN_OP_TRANSPOSE, QNN_OP_RESHAPE};
  EXPECT_EQ(fusion_validation_state.op_types, expected_ops);
  EXPECT_EQ(fusion_validation_state.transpose_perm, (std::vector<uint32_t>{0, 1, 3, 2, 4}));

  if (!test_case.reject_on_backend && !test_case.reject_on_affinity) {
    ASSERT_EQ(groups_.size(), 1u);
    EXPECT_EQ(groups_[0]->Type(), "Rank6ToRank5Fusion");
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 5u);
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), (std::vector<uint32_t>{2, 3, 4, 5, 6}));
    return;
  }

  ASSERT_EQ(groups_.size(), 3u);
  for (const auto& group : groups_) {
    EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
  EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 1u);
  ASSERT_NO_FATAL_FAILURE(CheckStandaloneTransposeRegistrations());
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_FusionValidation, QnnUnit_NodeGroupFusionValidationTest,
    ::testing::Values(FusionValidationCase{true, false, "BackendRejected"},
                      FusionValidationCase{false, false, "Accepted"},
                      FusionValidationCase{false, true, "AffinityRejected"},
                      FusionValidationCase{false, false, "FailedCandidateThenAccepted", true}),
    [](const ::testing::TestParamInfo<FusionValidationCase>& info) { return info.param.name; });

// Preserved pairs skip fusion; rank-5 support is checked by standalone validation.
struct Rank5TensorValidationMetadata {
  std::string name;
  std::vector<uint32_t> dims;
  Qnn_TensorType_t type;
  Qnn_DataType_t data_type;
  Qnn_Definition_t quantization_definition;
  Qnn_QuantizationEncoding_t quantization_encoding;
};

struct Rank5TransposeValidationMetadata {
  Rank5TensorValidationMetadata input;
  Rank5TensorValidationMetadata output;
  std::vector<uint32_t> param_dims;
  std::vector<uint32_t> perm;
};

struct Rank5ValidationState {
  bool reject_rank5_transpose = false;
  bool reject_rank4_transpose = false;
  std::vector<Rank5TransposeValidationMetadata> transposes;
};

Rank5ValidationState rank5_validation_state;
std::vector<int64_t> rank5_perm;

std::vector<uint32_t> ToUint32Vector(const std::vector<int64_t>& values) {
  std::vector<uint32_t> result;
  result.reserve(values.size());
  for (int64_t value : values) {
    result.push_back(static_cast<uint32_t>(value));
  }
  return result;
}

Qnn_ErrorHandle_t ValidateRank5Op(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = rank5_validation_state;
  if (std::string(op_config.v1.typeName) != QNN_OP_TRANSPOSE) {
    return QNN_SUCCESS;
  }
  EXPECT_EQ(op_config.v1.numOfInputs, 1u);
  EXPECT_EQ(op_config.v1.numOfParams, 1u);
  EXPECT_EQ(op_config.v1.numOfOutputs, 1u);
  if (op_config.v1.numOfInputs != 1 || op_config.v1.numOfParams != 1 || op_config.v1.numOfOutputs != 1) {
    return static_cast<Qnn_ErrorHandle_t>(1);
  }
  const auto& param = op_config.v1.params[0];
  EXPECT_EQ(param.paramType, QNN_PARAMTYPE_TENSOR);
  if (param.paramType != QNN_PARAMTYPE_TENSOR) {
    return static_cast<Qnn_ErrorHandle_t>(1);
  }
  EXPECT_STREQ(param.name, QNN_OP_TRANSPOSE_PARAM_PERM);
  EXPECT_EQ(qnn::GetQnnTensorDataType(param.tensorParam), QNN_DATATYPE_UINT_32);
  const auto& buffer = qnn::GetQnnTensorClientBuf(param.tensorParam);
  EXPECT_NE(buffer.data, nullptr);
  EXPECT_EQ(buffer.dataSize % sizeof(uint32_t), 0u);
  if (buffer.data == nullptr || buffer.dataSize % sizeof(uint32_t) != 0) {
    return static_cast<Qnn_ErrorHandle_t>(1);
  }

  // Copy metadata during each validation call, keeping the queries separate.
  const auto capture_tensor = [](const Qnn_Tensor_t& tensor) {
    const auto* dims = qnn::GetQnnTensorDims(tensor);
    const auto& qparams = qnn::GetQnnTensorQParams(tensor);
    return Rank5TensorValidationMetadata{qnn::GetQnnTensorName(tensor),
                                         {dims, dims + qnn::GetQnnTensorRank(tensor)},
                                         qnn::GetQnnTensorType(tensor),
                                         qnn::GetQnnTensorDataType(tensor),
                                         qparams.encodingDefinition,
                                         qparams.quantizationEncoding};
  };
  Rank5TransposeValidationMetadata transpose;
  transpose.input = capture_tensor(op_config.v1.inputTensors[0]);
  transpose.output = capture_tensor(op_config.v1.outputTensors[0]);
  const auto* param_dims = qnn::GetQnnTensorDims(param.tensorParam);
  transpose.param_dims.assign(param_dims, param_dims + qnn::GetQnnTensorRank(param.tensorParam));
  transpose.perm.resize(buffer.dataSize / sizeof(uint32_t));
  std::memcpy(transpose.perm.data(), buffer.data, buffer.dataSize);
  state.transposes.push_back(std::move(transpose));
  const auto& captured = state.transposes.back();
  if (captured.output.dims.size() == 5 && state.reject_rank5_transpose) {
    return static_cast<Qnn_ErrorHandle_t>(1);
  }
  if (state.reject_rank4_transpose && captured.output.dims.size() == 4) {
    return static_cast<Qnn_ErrorHandle_t>(1);
  }
  return QNN_SUCCESS;
}

struct Rank5ToRank4Case {
  const char* name;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> reshape1_shape;
  std::vector<int64_t> perm;
  bool reject_rank5;
  // Expected rank-4 rewrite; empty when the fusion must not fire.
  std::vector<uint32_t> r1_dims;
  std::vector<uint32_t> t_dims;
  std::vector<uint32_t> rank4_perm;
  // Insert a standalone Q -> DQ requantization between Reshape1 and the Transpose.
  bool requant_boundary = false;
  bool reject_rank4 = false;
  // Metadata-only overflow cases cannot flatten their element count into int64_t.
  std::vector<int64_t> output_shape = {};
};

class QnnUnit_NodeGroupRank5ToRank4Test : public QnnUnit_NodeGroupTest,
                                          public ::testing::WithParamInterface<Rank5ToRank4Case> {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeValueInfo*>(vi)->name;
      *out = name == "shape1" || name == "shape2" || name == "scale" || name == "zp";
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    // This graph has one attribute: the rank-5 transpose permutation.
    ctx_.stub_ort_api.ReadOpAttr = [](const OrtOpAttr*, OrtOpAttrType type, void* buffer,
                                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
      if (type != OrtOpAttrType::ORT_OP_ATTR_INTS) {
        return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Expected an integer-array attribute");
      }
      *out_size = rank5_perm.size() * sizeof(int64_t);
      if (buffer != nullptr) {
        if (buffer_size < *out_size) {
          return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Attribute buffer is too small");
        }
        std::memcpy(buffer, rank5_perm.data(), *out_size);
      }
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateRank5Op;
    rank5_validation_state = {};
    rank5_validation_state.reject_rank5_transpose = GetParam().reject_rank5;
    rank5_validation_state.reject_rank4_transpose = GetParam().reject_rank4;
    rank5_perm = GetParam().perm;
    x_.shape = GetParam().input_shape;
    r1_.shape = GetParam().reshape1_shape;
    q_.shape = r1_.shape;
    dq_.shape = r1_.shape;
    for (int64_t axis : rank5_perm) {
      t_.shape.push_back(r1_.shape[static_cast<size_t>(axis)]);
    }
    if (GetParam().output_shape.empty()) {
      y_.shape = {1};
      for (int64_t dim : x_.shape) {
        y_.shape[0] *= dim;
      }
    } else {
      y_.shape = GetParam().output_shape;
    }

    perm_attr_.name = "perm";
    perm_attr_.type = OrtOpAttrType::ORT_OP_ATTR_INTS;
    if (GetParam().requant_boundary) {
      // The Q -> DQ pair is not part of a QDQ group, so it is a real requantization the fusion must not drop.
      scale_.initializer_value = &scale_value_;
      zp_.initializer_value = &zp_value_;
      graph_.nodes = {
          {"reshape1", "Reshape", "", 13, {&x_, &shape1_}, {&r1_}, {}, 0},
          {"requant_q", "QuantizeLinear", "", 13, {&r1_, &scale_, &zp_}, {&q_}, {}, 1},
          {"requant_dq", "DequantizeLinear", "", 13, {&q_, &scale_, &zp_}, {&dq_}, {}, 2},
          {"transpose", "Transpose", "", 13, {&dq_}, {&t_}, {{"perm", &perm_attr_}}, 3},
          {"reshape2", "Reshape", "", 13, {&t_, &shape2_}, {&y_}, {}, 4},
      };
      graph_.initializers = {&shape1_, &shape2_, &scale_, &zp_};
    }
    for (const auto& node : graph_.nodes) {
      for (FakeValueInfo* input : node.inputs) {
        input->consumers.push_back(&node);
      }
      for (FakeValueInfo* output : node.outputs) {
        output->producer = &node;
      }
    }

    inputs_.names = {"x"};
    inputs_.indices = {{"x", 0}};
    outputs_.names = {"y"};
    outputs_.indices = {{"y", 0}};

    for (const auto& node : graph_.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
  }

  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo r1_{"r1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo t_{"t", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo shape1_{"shape1", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {5}};
  FakeValueInfo shape2_{"shape2", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}};
  FakeValueInfo q_{"q", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  FakeValueInfo dq_{"dq", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo scale_{"scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo zp_{"zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  FakeOrtValue scale_value_ = FakeOrtValue::MakeFloat(0.5f);
  FakeOrtValue zp_value_ = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 128);
  FakeOpAttr perm_attr_;
  FakeGraph graph_{{
                       {"reshape1", "Reshape", "", 13, {&x_, &shape1_}, {&r1_}, {}, 0},
                       {"transpose", "Transpose", "", 13, {&r1_}, {&t_}, {{"perm", &perm_attr_}}, 1},
                       {"reshape2", "Reshape", "", 13, {&t_, &shape2_}, {&y_}, {}, 2},
                   },
                   {&x_},
                   {&y_},
                   {&shape1_, &shape2_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

TEST_P(QnnUnit_NodeGroupRank5ToRank4Test, GetQnnNodeGroups_PreservesWindowPartitionFusion) {
  const auto& test_case = GetParam();
  ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());

  if (test_case.r1_dims.empty()) {
    ASSERT_EQ(groups_.size(), node_units_.size());
    for (const auto& group : groups_) {
      EXPECT_EQ(group->Type(), "OrtNodeUnit");
    }
    // Preserved pairs register nothing; rejected rank-4 attempts are rolled back.
    EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
    const size_t rank4_validation_count = test_case.reject_rank4 ? 1u : 0u;
    ASSERT_EQ(rank5_validation_state.transposes.size(), rank4_validation_count);
    if (test_case.reject_rank4) {
      EXPECT_EQ(rank5_validation_state.transposes.front().output.dims.size(), 4u);
    }

    // The normal standalone path validates the original rank-5 layout, including backend rejection.
    const auto transpose_group = std::find_if(groups_.begin(), groups_.end(), [](const auto& group) {
      return group->GetTargetNodeUnit()->OpType() == "Transpose";
    });
    ASSERT_NE(transpose_group, groups_.end());
    EXPECT_EQ((*transpose_group)->IsSupported(*wrapper_, logger_).IsOK(), !test_case.reject_rank5);
    ASSERT_EQ(rank5_validation_state.transposes.size(), rank4_validation_count + 1);
    const auto& standalone = rank5_validation_state.transposes.back();
    EXPECT_EQ(standalone.input.name, test_case.requant_boundary ? dq_.name : r1_.name);
    EXPECT_EQ(standalone.output.name, t_.name);
    EXPECT_EQ(standalone.input.dims, ToUint32Vector(r1_.shape));
    EXPECT_EQ(standalone.output.dims, ToUint32Vector(t_.shape));
    EXPECT_EQ(standalone.param_dims, (std::vector<uint32_t>{5}));
    EXPECT_EQ(standalone.perm, ToUint32Vector(test_case.perm));
    for (const auto* tensor : {&standalone.input, &standalone.output}) {
      EXPECT_EQ(tensor->type, QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(tensor->data_type, QNN_DATATYPE_FLOAT_32);
      EXPECT_EQ(tensor->quantization_definition, QNN_DEFINITION_UNDEFINED);
      EXPECT_EQ(tensor->quantization_encoding, QNN_QUANTIZATION_ENCODING_UNDEFINED);
    }

    if (test_case.reject_rank4) {
      // A later accepted standalone validation must not reuse rejected rank-4 registrations.
      rank5_validation_state.reject_rank5_transpose = false;
      ASSERT_TRUE((*transpose_group)->IsSupported(*wrapper_, logger_).IsOK());
      EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), ToUint32Vector(r1_.shape));
      EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDims(), ToUint32Vector(t_.shape));
      EXPECT_EQ(rank5_validation_state.transposes.back().param_dims, (std::vector<uint32_t>{5}));
      EXPECT_EQ(rank5_validation_state.transposes.back().perm, ToUint32Vector(test_case.perm));
    }
    return;
  }

  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "Rank5ToRank4Fusion");
  ASSERT_EQ(rank5_validation_state.transposes.size(), 1u);
  EXPECT_EQ(rank5_validation_state.transposes.front().output.dims.size(), 4u);
  // The original names hold the rank-4 rewrite.
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), test_case.r1_dims);
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDims(), test_case.t_dims);
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDataType(), QNN_DATATYPE_FLOAT_32);
  qnn::QnnParamWrapper perm_key(1, "transpose", QNN_OP_TRANSPOSE_PARAM_PERM,
                                std::vector<uint32_t>{4}, std::vector<uint32_t>(test_case.rank4_perm));
  ASSERT_TRUE(wrapper_->CreateQnnNode("check_rank4", QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_TRANSPOSE,
                                      {"r1"}, {"t"}, {perm_key.GetParamTensorName()}, /*do_op_validation=*/true));
  EXPECT_EQ(rank5_validation_state.transposes.back().perm, test_case.rank4_perm);
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_Rank5ToRank4, QnnUnit_NodeGroupRank5ToRank4Test,
    ::testing::Values(
        // Preserved axes are kept even when standalone rank-5 validation rejects the Transpose.
        // perm=[2,3,0,1,4] selects input axes 2,3, not permutation positions 0,1.
        Rank5ToRank4Case{"RejectedMergeAtStartKept", {6, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 0, 1, 4}, true, {}, {}, {}},
        // A different prefix makes [4,5] a new pair. Removing input axis 3 also shifts perm value 4.
        Rank5ToRank4Case{"NewPairMergeWithValueShift", {4, 5, 36}, {2, 3, 4, 5, 6}, {2, 3, 4, 0, 1}, true, {2, 3, 20, 6}, {20, 6, 2, 3}, {2, 3, 0, 1}},
        Rank5ToRank4Case{"NativeMergeAtStartKept", {6, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 0, 1, 4}, false, {}, {}, {}},
        // Window partition's trailing pair is newly formed by Reshape1.
        Rank5ToRank4Case{"NativeWindowPartition", {1, 12, 12, 8}, {3, 4, 3, 4, 8}, {0, 2, 1, 3, 4}, false, {3, 4, 3, 32}, {3, 3, 4, 32}, {0, 2, 1, 3}},
        // The same window-partition perm does not justify merging a pair that Reshape1 preserves.
        Rank5ToRank4Case{"NativeWindowPermPreservedPairKept", {6, 4, 5, 6}, {2, 3, 4, 5, 6}, {0, 2, 1, 3, 4}, false, {}, {}, {}},
        // Reshape1 splits channels, leaving the selected spatial pair unchanged.
        Rank5ToRank4Case{"NativeChannelSplitKept", {1, 6, 5, 64}, {1, 6, 5, 4, 16}, {0, 3, 1, 2, 4}, false, {}, {}, {}},
        Rank5ToRank4Case{"NativeChannelSplitLargeKept", {1, 199, 63, 1024}, {1, 199, 63, 4, 256}, {0, 3, 1, 2, 4}, false, {}, {}, {}},
        Rank5ToRank4Case{"NativeChannelSplitEightHeadsKept", {1, 199, 63, 256}, {1, 199, 63, 8, 32}, {0, 3, 1, 2, 4}, false, {}, {}, {}},
        Rank5ToRank4Case{"NativeChannelSplitNarrowHeadsKept", {1, 199, 63, 128}, {1, 199, 63, 8, 16}, {0, 3, 1, 2, 4}, false, {}, {}, {}},
        Rank5ToRank4Case{"RejectedChannelSplitKept", {1, 6, 5, 64}, {1, 6, 5, 4, 16}, {0, 3, 1, 2, 4}, true, {}, {}, {}},
        // Adding a leading singleton changes axis indices, but not the spatial pair's row-major position.
        Rank5ToRank4Case{"NativeLeadingSingletonKept", {4, 6, 5, 16}, {1, 4, 6, 5, 16}, {0, 2, 3, 1, 4}, false, {}, {}, {}},
        Rank5ToRank4Case{"NativeLeadingSingletonLargeKept", {4, 199, 63, 256}, {1, 4, 199, 63, 256}, {0, 2, 3, 1, 4}, false, {}, {}, {}},
        Rank5ToRank4Case{"RejectedLeadingSingletonKept", {4, 6, 5, 16}, {1, 4, 6, 5, 16}, {0, 2, 3, 1, 4}, true, {}, {}, {}},
        // Same attention permutations, but the spatial pair itself is newly split: retain fusion.
        Rank5ToRank4Case{"NativeNewSpatialPair", {1, 30, 64}, {1, 6, 5, 4, 16}, {0, 3, 1, 2, 4}, false, {1, 30, 4, 16}, {1, 4, 30, 16}, {0, 2, 1, 3}},
        Rank5ToRank4Case{"NativeNewSpatialPairInverse", {4, 30, 16}, {1, 4, 6, 5, 16}, {0, 2, 3, 1, 4}, false, {1, 4, 30, 16}, {1, 30, 4, 16}, {0, 2, 1, 3}},
        // Matching sizes at a different prefix are not the same pair of axes.
        Rank5ToRank4Case{"NativeCoincidentDimensionValues", {4, 5, 36}, {2, 3, 4, 5, 6}, {2, 3, 0, 1, 4}, false, {2, 3, 20, 6}, {20, 2, 3, 6}, {2, 0, 1, 3}},
        // No adjacent consecutive pair: no rewrite even when the backend rejects rank-5.
        Rank5ToRank4Case{"RejectedNoAdjacentPair", {6, 4, 5, 6}, {2, 3, 4, 5, 6}, {0, 2, 4, 1, 3}, true, {}, {}, {}},
        // A standalone requantization ends the pattern match, so the rejected rank-5 Transpose is not rewritten.
        Rank5ToRank4Case{"RejectedRequantBoundary", {6, 4, 5, 6}, {2, 3, 4, 5, 6}, {2, 3, 0, 1, 4}, true, {}, {}, {}, /*requant_boundary=*/true},
        // These pairs are not preserved, so rank-4 validation is attempted before standalone rank-5.
        Rank5ToRank4Case{"BothRanksRejected", {4, 5, 36}, {2, 3, 4, 5, 6}, {2, 3, 0, 1, 4}, true, {}, {}, {},
                         /*requant_boundary=*/false,
                         /*reject_rank4=*/true},
        Rank5ToRank4Case{"Rank4RejectedWindowPartition", {1, 12, 12, 8}, {3, 4, 3, 4, 8}, {0, 2, 1, 3, 4}, false, {}, {}, {}, false, /*reject_rank4=*/true},
        // Each individual dimension fits uint32_t, but the output prefix big*big*2 overflows uint64_t.
        Rank5ToRank4Case{"OutputPrefixOverflow", {4294967295, 4294967295, 2, 12}, {4294967295, 4294967295, 2, 3, 4}, {3, 4, 0, 2, 1}, false, {4294967295, 4294967295, 2, 12}, {12, 4294967295, 2, 4294967295}, {3, 0, 2, 1}, false, false, {4294967295, 4294967295, 2, 12}},
        // The output prefix fits; scanning the unmatched input pair overflows big*big*3 instead.
        Rank5ToRank4Case{"InputPrefixOverflow", {4294967295, 4294967295, 3, 2, 4}, {4294967295, 4294967295, 2, 3, 4}, {2, 3, 0, 4, 1}, false, {4294967295, 4294967295, 6, 4}, {6, 4294967295, 4, 4294967295}, {2, 0, 3, 1}, false, false, {4294967295, 4294967295, 3, 2, 4}}),
    [](const ::testing::TestParamInfo<Rank5ToRank4Case>& info) { return info.param.name; });

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
