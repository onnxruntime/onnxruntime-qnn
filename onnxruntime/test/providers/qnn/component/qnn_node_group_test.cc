// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_node_group/udo_fusion.h"
#include "core/providers/qnn/runtime/qnn/qnn_graph_emitter.h"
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
    qnn::SwapUDORegistrationsForTesting(saved_udo_packages_);
    InstallFakeGraphApiStubs(ctx_.stub_ort_api);
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** out) noexcept -> OrtStatus* {
      *out = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo = [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      if (value == nullptr) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, "Fake initializer has no data.");
      }
      *out = &reinterpret_cast<const FakeOrtValue*>(value)->float_data;
      return nullptr;
    };
    api_guard_ = std::make_unique<OrtGlobalApiOverride>(&ctx_.stub_ort_api);
    backend_ = std::make_unique<StubBackendManager>(ctx_.MakeApiPtrs(), logger_);
  }

  void TearDown() override {
    qnn::SwapUDORegistrationsForTesting(saved_udo_packages_);
  }

  std::unordered_map<std::string, std::vector<std::string>> saved_udo_packages_;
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
  if (std::string(op_config.v1.packageName) != QNN_OP_PACKAGE_NAME_QTI_AISW) {
    return static_cast<Qnn_ErrorHandle_t>(1);
  }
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
  bool register_udo = false;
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
  if (test_case.register_udo) {
    qnn::registerUDO("Reshape", "RejectedTestPackage");
  }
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
                      FusionValidationCase{false, false, "FailedCandidateThenAccepted", true},
                      FusionValidationCase{false, false, "UdoRejectedNativeFusionPreserved", false, true}),
    [](const ::testing::TestParamInfo<FusionValidationCase>& info) { return info.param.name; });

struct UdoValidationSnapshot {
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::vector<Qnn_TensorType_t> input_types;
  std::vector<Qnn_TensorType_t> output_types;
};

struct UdoValidationState {
  std::string expected_op_type = "GroupQueryAttention";
  bool reject_quantized = false;
  bool reject_all = false;
  bool expose_dq_output = false;
  bool expose_udo_output = false;
  std::vector<UdoValidationSnapshot> attempts;
};

UdoValidationState udo_validation_state;

Qnn_ErrorHandle_t ValidateUdoOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = udo_validation_state;
  EXPECT_STREQ(op_config.v1.packageName, "TestAttentionPackage");
  EXPECT_STREQ(op_config.v1.typeName, state.expected_op_type.c_str());
  UdoValidationSnapshot snapshot;
  for (uint32_t i = 0; i < op_config.v1.numOfInputs; ++i) {
    snapshot.input_names.emplace_back(qnn::GetQnnTensorName(op_config.v1.inputTensors[i]));
    snapshot.input_types.push_back(qnn::GetQnnTensorType(op_config.v1.inputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfOutputs; ++i) {
    snapshot.output_names.emplace_back(qnn::GetQnnTensorName(op_config.v1.outputTensors[i]));
    snapshot.output_types.push_back(qnn::GetQnnTensorType(op_config.v1.outputTensors[i]));
  }
  state.attempts.push_back(std::move(snapshot));
  const bool quantized = qnn::GetQnnTensorDataType(op_config.v1.inputTensors[0]) == QNN_DATATYPE_UFIXED_POINT_8;
  return state.reject_all || (state.reject_quantized && quantized) ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}

class QnnUnit_UdoTest : public QnnUnit_NodeGroupTest {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    udo_validation_state = {};
    qnn::registerUDO("GroupQueryAttention", "TestAttentionPackage");
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->initializer_value != nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeValueInfo*>(vi)->name;
      *out = name == "y" || name == "extra_y" ||
             (name == "dq_x" && udo_validation_state.expose_dq_output) ||
             (name == "udo_y" && udo_validation_state.expose_udo_output);
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateUdoOp;
    const auto affinity_path = std::filesystem::temp_directory_path() /
                               ("udo_affinity_" + std::to_string(std::random_device{}()) + "_" + std::to_string(std::random_device{}()) + ".json");
    {
      std::ofstream config(affinity_path);
      config << R"({"op_type":{"GroupQueryAttention":"HTP"}})";
      ASSERT_TRUE(config.good());
    }
    settings_.op_affinity = qnn::OpAffinityMap::FromConfigFile(affinity_path);
    std::filesystem::remove(affinity_path);
    scale_.initializer_value = &scale_value_;
    x_.consumers = {&graph_.nodes[0]};
    dq_x_.producer = &graph_.nodes[0];
    dq_x_.consumers = {&graph_.nodes[1]};
    udo_y_.producer = &graph_.nodes[1];
    udo_y_.consumers = {&graph_.nodes[2]};
    y_.producer = &graph_.nodes[2];
  }

  void GetGroups() {
    if (extra_group_op_ != nullptr) {
      graph_.nodes.insert(graph_.nodes.begin() + 2,
                          FakeNode{"extra", extra_group_op_, "", 13, {&udo_y_}, {&extra_y_}, {}, 3});
      graph_.nodes[3].inputs[0] = &extra_y_;
      x_.consumers = {&graph_.nodes[0]};
      dq_x_.producer = &graph_.nodes[0];
      dq_x_.consumers = {&graph_.nodes[1]};
      udo_y_.producer = &graph_.nodes[1];
      udo_y_.consumers = {&graph_.nodes[2]};
      extra_y_.producer = &graph_.nodes[2];
      extra_y_.consumers = {&graph_.nodes[3]};
      y_.producer = &graph_.nodes[3];
    }
    if (grouped_target_) {
      const size_t q_index = extra_group_op_ ? 3 : 2;
      std::vector<const OrtNode*> dq_nodes;
      for (const auto& node : graph_.nodes) {
        if (node.op_type == "DequantizeLinear") dq_nodes.push_back(node.AsNode());
      }
      QDQ::OrtNodeGroup qdq_group{dq_nodes, {graph_.nodes[q_index].AsNode()}, graph_.nodes[1].AsNode()};
      if (extra_group_op_) {
        if (std::string(extra_group_op_) == "Clip") {
          qdq_group.redundant_clip_node = graph_.nodes[2].AsNode();
        } else {
          qdq_group.output_reshape_node = graph_.nodes[2].AsNode();
        }
      }
      node_units_.push_back(std::make_unique<OrtNodeUnit>(graph_.AsGraph(), qdq_group, ctx_.stub_ort_api));
      original_group_ = node_units_.back().get();
      for (const OrtNode* node : original_group_->GetAllNodesInGroup()) {
        node_unit_map_.emplace(node, original_group_);
      }
    } else {
      for (const auto& node : graph_.nodes) {
        node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
        node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
      }
    }
    observer_unit_ = std::make_unique<OrtNodeUnit>(observer_.AsNode(), ctx_.stub_ort_api);
    node_unit_map_.emplace(observer_.AsNode(), observer_unit_.get());
    auto& inputs = input_info_;
    auto& outputs = output_info_;
    for (const auto* value : graph_.inputs) {
      inputs.indices.emplace(value->name, inputs.names.size());
      inputs.names.push_back(value->name);
    }
    for (const auto* value : graph_.outputs) {
      outputs.indices.emplace(value->name, outputs.names.size());
      outputs.names.push_back(value->name);
    }
    // Match the session default, which must preserve the explicit HTP config.
    settings_.op_affinity.SeedDefaultIfAbsent("GroupQueryAttention", qnn::QnnBackendType::CPU);
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs, outputs, settings_);
    ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());
  }

  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2}};
  FakeValueInfo dq_x_{"dq_x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo udo_y_{"udo_y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2}};
  FakeValueInfo extra_{"extra", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo extra_y_{"extra_y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo scale_{"scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeOrtValue scale_value_{FakeOrtValue::MakeFloat(0.5f)};
  FakeNode observer_{"observer", "Identity", "", 13, {}, {}};
  FakeGraph graph_{{
                       {"dq", "DequantizeLinear", "", 13, {&x_, &scale_}, {&dq_x_}, {}, 0},
                       {"attention", "GroupQueryAttention", "com.microsoft", 1, {&dq_x_}, {&udo_y_}, {}, 1},
                       {"q", "QuantizeLinear", "", 13, {&udo_y_, &scale_}, {&y_}, {}, 2},
                   },
                   {&x_},
                   {&y_},
                   {&scale_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unique_ptr<OrtNodeUnit> observer_unit_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo input_info_;
  qnn::GraphInputOutputInfo output_info_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  qnn::ModelSettings settings_;
  bool grouped_target_ = false;
  const char* extra_group_op_ = nullptr;
  const OrtNodeUnit* original_group_ = nullptr;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

TEST_F(QnnUnit_UdoTest, DefaultCpuAffinitySkipsUdoValidation) {
  settings_ = {};
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  ASSERT_EQ(groups_.size(), 3u);
  for (const auto& group : groups_) {
    EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

TEST_F(QnnUnit_UdoTest, FusedAcceptanceClaimsQdqAndPreservesContribTarget) {
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(udo_validation_state.attempts[0].output_names, (std::vector<std::string>{"y"}));
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), node_units_[1].get());
  EXPECT_EQ(groups_[0]->GetNodeUnits().size(), 3u);
}

TEST_F(QnnUnit_UdoTest, RejectedFusionRetriesFloatIoAndRollsBackQuantizedTensors) {
  udo_validation_state.reject_quantized = true;
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 2u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names[0], "x");
  EXPECT_EQ(udo_validation_state.attempts[1].input_names[0], "dq_x");
  EXPECT_EQ(udo_validation_state.attempts[1].output_names[0], "udo_y");
  ASSERT_EQ(groups_.size(), 3u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[1]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[1]->GetNodeUnits().size(), 1u);
  EXPECT_EQ(groups_[2]->Type(), "OrtNodeUnit");
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("x"));
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("y"));
  EXPECT_TRUE(wrapper_->IsQnnTensorWrapperExist("dq_x"));
  EXPECT_TRUE(wrapper_->IsQnnTensorWrapperExist("udo_y"));
}

TEST_F(QnnUnit_UdoTest, BothRejectedRetainsStandaloneNodesAndRollsBackAllTensors) {
  udo_validation_state.reject_all = true;
  graph_.nodes[1].inputs.push_back(nullptr);
  graph_.nodes[1].outputs.push_back(nullptr);
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_EQ(udo_validation_state.attempts.size(), 2u);
  ASSERT_EQ(groups_.size(), 3u);
  for (const auto& group : groups_) {
    EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

TEST_F(QnnUnit_UdoTest, OptionalInputAndOutputHolesRetainTheirPositions) {
  graph_.nodes[1].inputs = {&dq_x_, nullptr, &extra_};
  graph_.nodes[1].outputs = {&udo_y_, nullptr, &extra_y_};
  graph_.inputs.push_back(&extra_);
  graph_.outputs.push_back(&extra_y_);
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  const auto& attempt = udo_validation_state.attempts[0];
  ASSERT_EQ(attempt.input_types.size(), 3u);
  ASSERT_EQ(attempt.output_types.size(), 3u);
  EXPECT_EQ(attempt.input_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_EQ(attempt.output_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_EQ(attempt.input_names[2], "extra");
  EXPECT_EQ(attempt.output_names[2], "extra_y");
}

TEST_F(QnnUnit_UdoTest, ExplicitTrailingEmptySlotsArePreservedWithoutSchemaPadding) {
  graph_.nodes[1].inputs.push_back(nullptr);
  graph_.nodes[1].outputs.push_back(nullptr);
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  const auto& attempt = udo_validation_state.attempts[0];
  ASSERT_EQ(attempt.input_types.size(), 2u);
  ASSERT_EQ(attempt.output_types.size(), 2u);
  EXPECT_EQ(attempt.input_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_EQ(attempt.output_types[1], QNN_TENSOR_TYPE_NULL);
}

TEST_F(QnnUnit_UdoTest, ClaimedQuantizeNodeIsNotClaimedAgain) {
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(groups_.size(), 1u);
  std::unordered_map<const OrtNodeUnit*, const qnn::IQnnNodeGroup*> claimed{
      {node_units_[2].get(), groups_[0].get()}};
  EXPECT_EQ(qnn::UDOQDQFusion::TryFusion("GroupQueryAttention", "TestAttentionPackage", *wrapper_,
                                         *node_units_[1], node_unit_map_, claimed, logger_, qnn::UDOQDQFusion::Mode::Fused),
            nullptr);
  EXPECT_EQ(udo_validation_state.attempts.size(), 1u);
}

class QnnUnit_UdoMemberAffinityTest : public QnnUnit_UdoTest,
                                      public ::testing::WithParamInterface<const char*> {};

TEST_P(QnnUnit_UdoMemberAffinityTest, RejectedAbsorbedMemberRetriesOriginalIo) {
  settings_.op_affinity.SeedDefaultIfAbsent(GetParam(), qnn::QnnBackendType::CPU);
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 2u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(udo_validation_state.attempts[1].input_names, (std::vector<std::string>{"dq_x"}));
  EXPECT_EQ(udo_validation_state.attempts[1].output_names, (std::vector<std::string>{"udo_y"}));
  ASSERT_EQ(groups_.size(), 3u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[1]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[1]->GetNodeUnits().size(), 1u);
  EXPECT_EQ(groups_[2]->Type(), "OrtNodeUnit");
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("x"));
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("y"));
  EXPECT_TRUE(wrapper_->IsQnnTensorWrapperExist("dq_x"));
  EXPECT_TRUE(wrapper_->IsQnnTensorWrapperExist("udo_y"));
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoAffinity, QnnUnit_UdoMemberAffinityTest,
                         ::testing::Values("DequantizeLinear", "QuantizeLinear"));

class QnnUnit_UdoNoQdqTest : public QnnUnit_UdoTest,
                             public ::testing::WithParamInterface<bool> {};

TEST_P(QnnUnit_UdoNoQdqTest, ValidatesOriginalIoOnlyOnce) {
  udo_validation_state.reject_all = GetParam();
  graph_.nodes = {{"attention", "GroupQueryAttention", "com.microsoft", 1, {&dq_x_}, {&udo_y_}, {}, 0}};
  graph_.inputs = {&dq_x_};
  graph_.outputs = {&udo_y_};
  dq_x_.producer = nullptr;
  dq_x_.consumers = {&graph_.nodes[0]};
  udo_y_.producer = &graph_.nodes[0];
  udo_y_.consumers.clear();
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"dq_x"}));
  EXPECT_EQ(udo_validation_state.attempts[0].output_names, (std::vector<std::string>{"udo_y"}));
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), GetParam() ? "OrtNodeUnit" : "UDOQDQFusion");
  if (GetParam()) {
    EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
  }
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoNoQdq, QnnUnit_UdoNoQdqTest, ::testing::Bool());

class QnnUnit_UdoLayoutTest : public QnnUnit_UdoTest,
                              public ::testing::WithParamInterface<bool> {};

TEST_P(QnnUnit_UdoLayoutTest, OriginalLayoutTargetRetainsNativeFallbackBeforeValidation) {
  grouped_target_ = GetParam();
  udo_validation_state.expected_op_type = "MaxRoiPool";
  graph_.nodes[1].op_type = "MaxRoiPool";
  graph_.nodes[1].domain = "";
  // A runtime ROI input must survive even when native MaxRoiPool declines it.
  graph_.nodes[1].inputs.push_back(&extra_);
  graph_.inputs.push_back(&extra_);
  qnn::registerUDO("MaxRoiPool", "TestAttentionPackage");
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
  EXPECT_EQ(graph_.nodes[1].domain, "");
  EXPECT_EQ(graph_.nodes[1].inputs[1], &extra_);
  ASSERT_EQ(groups_.size(), grouped_target_ ? 1u : 3u);
  EXPECT_EQ(node_units_.size(), grouped_target_ ? 1u : 3u);
  for (size_t i = 0; i < graph_.nodes.size(); ++i) {
    EXPECT_EQ(node_unit_map_.at(graph_.nodes[i].AsNode()),
              grouped_target_ ? original_group_ : node_units_[i].get());
  }
  for (const auto& group : groups_) {
    EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
  if (grouped_target_) {
    EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  }
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoLayout, QnnUnit_UdoLayoutTest, ::testing::Bool());

TEST_F(QnnUnit_UdoTest, InternalNhwcSingletonSkipsCustomPackageValidation) {
  graph_.nodes[1].domain = kMSInternalNHWCDomain;
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  ASSERT_EQ(groups_.size(), 3u);
  EXPECT_EQ(node_units_.size(), 3u);
  for (size_t i = 0; i < graph_.nodes.size(); ++i) {
    EXPECT_EQ(node_unit_map_.at(graph_.nodes[i].AsNode()), node_units_[i].get());
  }
  for (const auto& group : groups_) {
    EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

TEST_F(QnnUnit_UdoTest, InternalNhwcQdqGroupSkipsCustomPackageValidation) {
  graph_.nodes[1].domain = kMSInternalNHWCDomain;
  grouped_target_ = true;
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  EXPECT_EQ(node_units_.size(), 1u);
  for (const auto& node : graph_.nodes) {
    EXPECT_EQ(node_unit_map_.at(node.AsNode()), original_group_);
  }
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

TEST_F(QnnUnit_UdoTest, QdqGroupAcceptanceClaimsTheOriginalGroup) {
  grouped_target_ = true;
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(udo_validation_state.attempts[0].output_names, (std::vector<std::string>{"y"}));
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  ASSERT_EQ(groups_[0]->GetNodeUnits().size(), 1u);
  EXPECT_EQ(node_units_.size(), 1u);
  for (const auto& node : graph_.nodes) {
    EXPECT_EQ(node_unit_map_.at(node.AsNode()), original_group_);
  }
}

TEST_F(QnnUnit_UdoTest, RejectedQdqGroupPreservesNativeGroupWithoutFloatRetry) {
  grouped_target_ = true;
  // The package accepts original float I/O, but only grouped I/O may be tried.
  udo_validation_state.reject_quantized = true;
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(udo_validation_state.attempts[0].output_names, (std::vector<std::string>{"y"}));
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  EXPECT_EQ(original_group_->GetAllNodesInGroup().size(), 3u);
  EXPECT_EQ(node_units_.size(), 1u);
  for (const auto& node : graph_.nodes) {
    EXPECT_EQ(node_unit_map_.at(node.AsNode()), original_group_);
  }
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

TEST_F(QnnUnit_UdoTest, QdqGroupPreservesOptionalInputAndOutputSlots) {
  grouped_target_ = true;
  graph_.nodes[1].inputs = {&dq_x_, nullptr, &extra_};
  graph_.nodes[1].outputs = {&udo_y_, nullptr, &extra_y_};
  graph_.inputs.push_back(&extra_);
  graph_.outputs.push_back(&extra_y_);
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  const auto& attempt = udo_validation_state.attempts[0];
  ASSERT_EQ(attempt.input_types.size(), 3u);
  ASSERT_EQ(attempt.output_types.size(), 3u);
  EXPECT_EQ(attempt.input_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_EQ(attempt.output_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_EQ(attempt.input_names[2], "extra");
  EXPECT_EQ(attempt.output_names[2], "extra_y");
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
}

TEST_F(QnnUnit_UdoTest, QdqGroupAffinityRejectionRetainsOriginalGroup) {
  grouped_target_ = true;
  settings_ = {};
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  EXPECT_EQ(node_units_.size(), 1u);
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

TEST_F(QnnUnit_UdoTest, RepeatedInputUseFusesOneDqNodeAndKeepsBothInputPositions) {
  graph_.nodes[1].inputs = {&dq_x_, &dq_x_};
  dq_x_.consumers = {&graph_.nodes[1], &graph_.nodes[1]};
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x", "x"}));
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->GetNodeUnits().size(), 3u);
}

class QnnUnit_UdoAttributeWidthTest : public QnnUnit_UdoTest,
                                      public ::testing::WithParamInterface<std::tuple<bool, int64_t>> {
 protected:
  void SetUp() override {
    QnnUnit_UdoTest::SetUp();
    ctx_.stub_ort_api.Node_GetNumAttributes = [](const OrtNode* node, size_t* count) noexcept -> OrtStatus* {
      *count = reinterpret_cast<const FakeNode*>(node)->attrs.size();
      return nullptr;
    };
    ctx_.stub_ort_api.Node_GetAttributes = [](const OrtNode* node, const OrtOpAttr** attrs, size_t) noexcept -> OrtStatus* {
      size_t i = 0;
      for (const auto& entry : reinterpret_cast<const FakeNode*>(node)->attrs) attrs[i++] = entry.second->AsOpAttr();
      return nullptr;
    };
    ctx_.stub_ort_api.OpAttr_GetName = [](const OrtOpAttr* attr, const char** name) noexcept -> OrtStatus* {
      *name = reinterpret_cast<const FakeOpAttr*>(attr)->name.c_str();
      return nullptr;
    };
  }
};

TEST_P(QnnUnit_UdoAttributeWidthTest, Int32AbiRejectsOutOfRangeWithoutThrowing) {
  const auto [is_list, value] = GetParam();
  FakeOpAttr attr = is_list ? FakeOpAttr::MakeInt64s("ends", {1, value}) : FakeOpAttr::MakeInt64("axis", value);
  graph_.nodes[1].attrs.emplace(attr.name, &attr);
  ASSERT_NO_THROW(GetGroups());
  const bool fits = value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max();
  EXPECT_EQ(udo_validation_state.attempts.size(), fits ? 1u : 0u);
  ASSERT_EQ(groups_.size(), fits ? 1u : 3u);
  if (!fits) {
    EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
    for (const auto& group : groups_) EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoAttributeWidth, QnnUnit_UdoAttributeWidthTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Values(
                                                                   static_cast<int64_t>(std::numeric_limits<int32_t>::min()),
                                                                   static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                                                                   std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max())));

class QnnUnit_UdoEncodingTest : public QnnUnit_UdoTest,
                                public ::testing::WithParamInterface<std::tuple<bool, int>> {};

TEST_P(QnnUnit_UdoEncodingTest, DistinctDqsOfOneTensorRequireEqualEncoding) {
  const auto [grouped, difference] = GetParam();
  const bool same_encoding = difference == 0;
  grouped_target_ = grouped;
  FakeValueInfo scale2{"scale2", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeOrtValue scale2_value = FakeOrtValue::MakeFloat(difference == 1 ? 0.25f : 0.5f);
  scale2.initializer_value = &scale2_value;
  graph_.initializers.push_back(&scale2);
  graph_.nodes.push_back({"dq2", "DequantizeLinear", "", 13, {&x_, &scale2}, {&extra_}, {}, 3});
  FakeValueInfo zp2{"zp2", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  FakeOrtValue zp2_value;
  FakeOpAttr axis2 = FakeOpAttr::MakeInt64("axis", 0);
  if (difference == 2) {
    zp2_value.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    const uint32_t one = 1;
    std::memcpy(&zp2_value.float_data, &one, sizeof(one));
    zp2.initializer_value = &zp2_value;
    graph_.initializers.push_back(&zp2);
    graph_.nodes[3].inputs.push_back(&zp2);
  } else if (difference == 3) {
    for (auto* value : {&x_, &dq_x_, &extra_, &udo_y_, &y_}) value->shape = {2, 2};
    scale_.shape = scale2.shape = scale_value_.shape = scale2_value.shape = {2};
    scale_value_.dummy_name = scale2_value.dummy_name = "channels";
    graph_.nodes[3].attrs.emplace("axis", &axis2);
    static const auto original_data = ctx_.stub_ort_api.GetTensorData;
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      if (value != nullptr && reinterpret_cast<const FakeOrtValue*>(value)->dummy_name == "channels") {
        static constexpr std::array<float, 2> scales{0.5f, 0.5f};
        *out = scales.data();
        return nullptr;
      }
      return original_data(value, out);
    };
  }
  graph_.nodes[1].inputs = {&dq_x_, &extra_};
  x_.consumers = {&graph_.nodes[0], &graph_.nodes[3]};
  dq_x_.producer = &graph_.nodes[0];
  dq_x_.consumers = {&graph_.nodes[1]};
  extra_.producer = &graph_.nodes[3];
  extra_.consumers = {&graph_.nodes[1]};
  udo_y_.producer = &graph_.nodes[1];
  udo_y_.consumers = {&graph_.nodes[2]};
  y_.producer = &graph_.nodes[2];
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  if (same_encoding) {
    ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
    EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x", "x"}));
    ASSERT_EQ(groups_.size(), 1u);
    EXPECT_EQ(groups_[0]->Type(), "UDOQDQFusion");
  } else if (grouped) {
    EXPECT_TRUE(udo_validation_state.attempts.empty());
    EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
    ASSERT_EQ(groups_.size(), 1u);
    EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
    EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  } else {
    ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
    EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"dq_x", "extra"}));
    EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("x"));
    ASSERT_EQ(groups_.size(), 4u);
    EXPECT_EQ(groups_[1]->Type(), "UDOQDQFusion");
    EXPECT_EQ(groups_[1]->GetNodeUnits().size(), 1u);
  }
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoEncoding, QnnUnit_UdoEncodingTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Range(0, 4)));

class QnnUnit_UdoInvalidSlotTest : public QnnUnit_UdoTest,
                                   public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(QnnUnit_UdoInvalidSlotTest, PresentUnparseableTensorCannotBecomeAnOptionalSlot) {
  const auto [grouped, is_output] = GetParam();
  grouped_target_ = grouped;
  extra_.name = "unparseable";
  if (is_output) {
    graph_.nodes[1].outputs.push_back(&extra_);
    graph_.outputs.push_back(&extra_);
  } else {
    graph_.nodes[1].inputs.push_back(&extra_);
    graph_.inputs.push_back(&extra_);
  }
  static const auto original = ctx_.stub_ort_api.CastTypeInfoToTensorInfo;
  ctx_.stub_ort_api.CastTypeInfoToTensorInfo = [](const OrtTypeInfo* info, const OrtTensorTypeAndShapeInfo** out) noexcept -> OrtStatus* {
    if (reinterpret_cast<const FakeValueInfo*>(info)->name == "unparseable") {
      *out = nullptr;
      return nullptr;
    }
    return original(info, out);
  };
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
  ASSERT_EQ(groups_.size(), grouped ? 1u : 3u);
  for (const auto& group : groups_) EXPECT_EQ(group->Type(), "OrtNodeUnit");
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoInvalidSlot, QnnUnit_UdoInvalidSlotTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

class QnnUnit_UdoSlotBindingTest : public QnnUnit_UdoTest,
                                   public ::testing::WithParamInterface<bool> {};

TEST_P(QnnUnit_UdoSlotBindingTest, ValidationAndCompositionUseTheSameGraphSafeNullSlots) {
  grouped_target_ = GetParam();
  x_.name = "attention_null_input_1_2";
  y_.name = "attention_null_output_1_2";
  FakeValueInfo input_collision{"attention_null_input_1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo output_collision{"attention_null_output_1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo input_collision1{"attention_null_input_1_1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeValueInfo output_collision1{"attention_null_output_1_1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  graph_.initializers.insert(graph_.initializers.end(), {&input_collision, &output_collision, &input_collision1, &output_collision1});
  graph_.nodes[1].inputs.push_back(nullptr);
  graph_.nodes[1].outputs.push_back(nullptr);
  qnn::utils::UniqueNameGenerator().Reset();
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(groups_.size(), 1u);
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  const auto validated = udo_validation_state.attempts[0];
  EXPECT_EQ(validated.input_names[1], "attention_null_input_1_3");
  EXPECT_EQ(validated.output_names[1], "attention_null_output_1_3");
  qnn::utils::UniqueNameGenerator().Reset();
  qnn::utils::UniqueNameGenerator().New("attention", "_null_input_1");
  qnn::utils::UniqueNameGenerator().New("attention", "_null_output_1");
  ASSERT_TRUE(groups_[0]->AddToModelBuilder(*wrapper_, logger_).IsOK());
  auto& api = backend_->QnnInterface();
  api.graphCreate = [](Qnn_ContextHandle_t context, const char*, const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
    *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
    return QNN_SUCCESS;
  };
  api.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
  api.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t op) { return ValidateUdoOp(nullptr, op); };
  qnn::QnnGraphEmitter emitter(api, [](const Qnn_OpConfig_t&) { return Ort::Status(); });
  ASSERT_TRUE(wrapper_->CreateQnnGraph(emitter, reinterpret_cast<Qnn_ContextHandle_t>(1), "test", nullptr));
  ASSERT_TRUE(wrapper_->ComposeQnnGraph());
  ASSERT_EQ(udo_validation_state.attempts.size(), 2u);
  const auto& emitted = udo_validation_state.attempts[1];
  EXPECT_EQ(emitted.input_names, validated.input_names);
  EXPECT_EQ(emitted.output_names, validated.output_names);
  EXPECT_EQ(emitted.input_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_EQ(emitted.output_types[1], QNN_TENSOR_TYPE_NULL);
  EXPECT_NE(emitted.input_types[0], QNN_TENSOR_TYPE_NULL);
  EXPECT_NE(emitted.output_types[0], QNN_TENSOR_TYPE_NULL);
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoSlotBinding, QnnUnit_UdoSlotBindingTest, ::testing::Bool());

class QnnUnit_UdoInvalidGroupBoundaryTest : public QnnUnit_UdoTest,
                                            public ::testing::WithParamInterface<bool> {};

TEST_P(QnnUnit_UdoInvalidGroupBoundaryTest, FailedBoundaryParseCannotValidateFloatIoForAGroup) {
  grouped_target_ = true;
  (GetParam() ? x_ : y_).name = "unparseable_boundary";
  static const auto original = ctx_.stub_ort_api.CastTypeInfoToTensorInfo;
  ctx_.stub_ort_api.CastTypeInfoToTensorInfo = [](const OrtTypeInfo* info, const OrtTensorTypeAndShapeInfo** out) noexcept -> OrtStatus* {
    if (reinterpret_cast<const FakeValueInfo*>(info)->name == "unparseable_boundary") {
      *out = nullptr;
      return nullptr;
    }
    return original(info, out);
  };
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoInvalidGroupBoundary, QnnUnit_UdoInvalidGroupBoundaryTest, ::testing::Bool());

class QnnUnit_UdoExtraGroupNodeTest : public QnnUnit_UdoTest,
                                      public ::testing::WithParamInterface<const char*> {};

TEST_P(QnnUnit_UdoExtraGroupNodeTest, RetainsGroupWithAdditionalNodesForNativeFallback) {
  grouped_target_ = true;
  extra_group_op_ = GetParam();
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), original_group_);
  EXPECT_EQ(original_group_->GetAllNodesInGroup().size(), 4u);
  EXPECT_EQ(node_units_.size(), 1u);
  for (const auto& node : graph_.nodes) {
    EXPECT_EQ(node_unit_map_.at(node.AsNode()), original_group_);
  }
  EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoExtraGroupNodes, QnnUnit_UdoExtraGroupNodeTest,
                         ::testing::Values("Clip", "Reshape"));

TEST_F(QnnUnit_UdoTest, QuantizeScaleConsumerIsNotFusedAsData) {
  static const auto get_consumers = ctx_.stub_ort_api.ValueInfo_GetValueConsumers;
  ctx_.stub_ort_api.ValueInfo_GetValueConsumers = [](const OrtValueInfo* vi, const OrtNode** consumers,
                                                     int64_t* indices, size_t count) noexcept -> OrtStatus* {
    OrtStatus* status = get_consumers(vi, consumers, indices, count);
    if (status == nullptr && count != 0 && reinterpret_cast<const FakeValueInfo*>(vi)->name == "udo_y") {
      indices[0] = 1;
    }
    return status;
  };
  graph_.nodes[2].inputs = {&extra_, &udo_y_};
  graph_.inputs.push_back(&extra_);
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names[0], "dq_x");
  EXPECT_EQ(udo_validation_state.attempts[0].output_names[0], "udo_y");
  EXPECT_EQ(groups_.size(), 3u);
}

class QnnUnit_UdoBoundaryTest : public QnnUnit_UdoTest,
                                public ::testing::WithParamInterface<int> {};

TEST_P(QnnUnit_UdoBoundaryTest, UnsafeBoundarySkipsFusionAndRetainsQdq) {
  const int boundary = GetParam();
  if (boundary == 0) dq_x_.consumers.push_back(&observer_);
  if (boundary == 1) udo_y_.consumers.push_back(&observer_);
  if (boundary == 2) udo_y_.consumers.insert(udo_y_.consumers.begin(), &observer_);
  if (boundary == 3) {
    udo_validation_state.expose_dq_output = true;
    graph_.outputs.push_back(&dq_x_);
  }
  if (boundary == 4) {
    udo_validation_state.expose_udo_output = true;
    graph_.outputs.push_back(&udo_y_);
  }
  ASSERT_NO_FATAL_FAILURE(GetGroups());
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].input_names[0], "dq_x");
  EXPECT_EQ(udo_validation_state.attempts[0].output_names[0], "udo_y");
  ASSERT_EQ(groups_.size(), 3u);
  EXPECT_EQ(groups_[1]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[1]->GetNodeUnits().size(), 1u);
}

INSTANTIATE_TEST_SUITE_P(QnnUnit_UdoBoundaries, QnnUnit_UdoBoundaryTest, ::testing::Range(0, 5));

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
