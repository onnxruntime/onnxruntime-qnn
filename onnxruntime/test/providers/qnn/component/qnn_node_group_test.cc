// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_length_fusion.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/runtime/interfaces/graph_emitter_interface.h"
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
  std::string reject_package;  // reject op configs from this op package
  std::vector<std::string> packages;
  std::vector<std::string> op_types;
  std::vector<uint32_t> transpose_perm;
  std::vector<TransposeValidationMetadata> transposes;
};

FusionValidationState fusion_validation_state;

Qnn_ErrorHandle_t ValidateFusionOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = fusion_validation_state;
  state.packages.emplace_back(op_config.v1.packageName);
  if (state.packages.back() == state.reject_package) {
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

struct SequenceAtTensorMetadata {
  std::string name;
  Qnn_TensorType_t type;
  Qnn_DataType_t data_type;
  std::vector<uint32_t> dims;
  std::vector<uint8_t> data;

  bool operator==(const SequenceAtTensorMetadata& other) const {
    return name == other.name && type == other.type && data_type == other.data_type &&
           dims == other.dims && data == other.data;
  }
};

struct SequenceAtParamMetadata {
  std::string name;
  Qnn_ParamType_t type;
  Qnn_DataType_t scalar_type{};
  int64_t scalar_value = 0;
  SequenceAtTensorMetadata tensor{};

  bool operator==(const SequenceAtParamMetadata& other) const {
    return name == other.name && type == other.type &&
           (type == QNN_PARAMTYPE_SCALAR ? scalar_type == other.scalar_type && scalar_value == other.scalar_value
                                         : tensor == other.tensor);
  }
};

struct SequenceAtOpMetadata {
  std::string name;
  std::string package;
  std::string type;
  std::vector<SequenceAtTensorMetadata> inputs;
  std::vector<SequenceAtTensorMetadata> outputs;
  std::vector<SequenceAtParamMetadata> params;
  int32_t normalized_position = -1;
};

struct SequenceAtValidationState {
  size_t reject_operation = 0;
  size_t graph_add_calls = 0;
  size_t tensor_create_calls = 0;
  std::vector<SequenceAtOpMetadata> operations;
  std::vector<SequenceAtOpMetadata> emitted;
};

SequenceAtValidationState sequence_at_validation_state;

SequenceAtTensorMetadata CaptureSequenceAtTensor(const Qnn_Tensor_t& tensor) {
  SequenceAtTensorMetadata result{};
  const char* name = qnn::GetQnnTensorName(tensor);
  EXPECT_NE(name, nullptr);
  if (name != nullptr) result.name = name;
  result.type = qnn::GetQnnTensorType(tensor);
  result.data_type = qnn::GetQnnTensorDataType(tensor);
  const auto rank = qnn::GetQnnTensorRank(tensor);
  const auto* dims = qnn::GetQnnTensorDims(tensor);
  if (rank != 0) {
    EXPECT_NE(dims, nullptr);
    if (dims != nullptr) result.dims.assign(dims, dims + rank);
  }
  if (result.type == QNN_TENSOR_TYPE_STATIC) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    EXPECT_NE(buffer.data, nullptr);
    if (buffer.data != nullptr) {
      const auto* bytes = static_cast<const uint8_t*>(buffer.data);
      result.data.assign(bytes, bytes + buffer.dataSize);
    }
  }
  return result;
}

SequenceAtOpMetadata CaptureSequenceAtOp(const Qnn_OpConfig_t& op_config) {
  SequenceAtOpMetadata operation;
  EXPECT_NE(op_config.v1.name, nullptr);
  EXPECT_NE(op_config.v1.packageName, nullptr);
  EXPECT_NE(op_config.v1.typeName, nullptr);
  if (op_config.v1.name != nullptr) operation.name = op_config.v1.name;
  if (op_config.v1.packageName != nullptr) operation.package = op_config.v1.packageName;
  if (op_config.v1.typeName != nullptr) operation.type = op_config.v1.typeName;
  for (uint32_t i = 0; i < op_config.v1.numOfInputs; ++i) {
    operation.inputs.push_back(CaptureSequenceAtTensor(op_config.v1.inputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfOutputs; ++i) {
    operation.outputs.push_back(CaptureSequenceAtTensor(op_config.v1.outputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfParams; ++i) {
    const auto& param = op_config.v1.params[i];
    SequenceAtParamMetadata metadata{};
    EXPECT_NE(param.name, nullptr);
    if (param.name != nullptr) metadata.name = param.name;
    metadata.type = param.paramType;
    if (param.paramType == QNN_PARAMTYPE_SCALAR) {
      metadata.scalar_type = param.scalarParam.dataType;
      switch (metadata.scalar_type) {
        case QNN_DATATYPE_INT_32:
          metadata.scalar_value = param.scalarParam.int32Value;
          break;
        case QNN_DATATYPE_UINT_32:
          metadata.scalar_value = param.scalarParam.uint32Value;
          break;
        default:
          ADD_FAILURE() << "Unexpected SequenceAt scalar datatype " << metadata.scalar_type;
      }
    } else {
      EXPECT_EQ(param.paramType, QNN_PARAMTYPE_TENSOR);
      if (param.paramType == QNN_PARAMTYPE_TENSOR) metadata.tensor = CaptureSequenceAtTensor(param.tensorParam);
    }
    operation.params.push_back(std::move(metadata));
  }
  if (operation.type == QNN_OP_GATHER && operation.inputs.size() == 2) {
    const auto& index = operation.inputs[1];
    EXPECT_EQ(index.type, QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(index.data.size(), sizeof(int32_t));
    if (index.data.size() == sizeof(int32_t)) {
      std::memcpy(&operation.normalized_position, index.data.data(), sizeof(int32_t));
    }
  }
  return operation;
}

Qnn_ErrorHandle_t ValidateSequenceAtOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = sequence_at_validation_state;
  state.operations.push_back(CaptureSequenceAtOp(op_config));
  return state.operations.size() == state.reject_operation ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}

struct SequenceAtValidationCase {
  const char* name;
  size_t reject_operation = 0;
  size_t element_count = 3;
  bool fp16 = false;
  bool graph_output = true;
};

// Own typed payloads independently of the shared fake-value metadata schema.
struct SequenceInitializerValue {
  SequenceInitializerValue() { Values().emplace(value.AsOrtValue(), this); }
  ~SequenceInitializerValue() { Values().erase(value.AsOrtValue()); }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(SequenceInitializerValue);

  static OrtStatus* GetTensorData(const OrtValue* handle, const void** out) noexcept {
    const auto& values = Values();
    const auto it = values.find(handle);
    if (it != values.end()) {
      const auto& initializer = *it->second;
      const auto& shape = initializer.value.shape;
      const bool element_tensor = shape.size() == 2 && shape[0] == 2 && shape[1] == 3;
      switch (initializer.value.elem_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
          if (!shape.empty()) break;
          *out = initializer.int64_data.data();
          return nullptr;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
          if (!element_tensor) break;
          *out = initializer.float32_data.data();
          return nullptr;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
          if (!element_tensor) break;
          *out = initializer.float16_data.data();
          return nullptr;
        default:
          break;
      }
    }
    *out = nullptr;
    return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Unknown sequence initializer or invalid type/shape");
  }

  FakeOrtValue value;
  std::array<int64_t, 1> int64_data{};
  std::array<float, 6> float32_data{};
  std::array<uint16_t, 6> float16_data{};

 private:
  static std::unordered_map<const OrtValue*, const SequenceInitializerValue*>& Values() {
    static std::unordered_map<const OrtValue*, const SequenceInitializerValue*> values;
    return values;
  }
};

class QnnUnit_SequenceAtFusionValidationTest : public QnnUnit_NodeGroupTest,
                                               public ::testing::WithParamInterface<SequenceAtValidationCase> {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->initializer_value != nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** out) noexcept -> OrtStatus* {
      *out = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      return SequenceInitializerValue::GetTensorData(value, out);
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateSequenceAtOp;
    backend_->QnnInterface().graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                              const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
      *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
      return QNN_SUCCESS;
    };
    backend_->QnnInterface().graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t op_config) -> Qnn_ErrorHandle_t {
      ++sequence_at_validation_state.graph_add_calls;
      sequence_at_validation_state.emitted.push_back(CaptureSequenceAtOp(op_config));
      return QNN_SUCCESS;
    };
    backend_->QnnInterface().tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
      ++sequence_at_validation_state.tensor_create_calls;
      return QNN_SUCCESS;
    };
    sequence_at_validation_state = {};
    qnn::utils::UniqueNameGenerator().Reset();
  }

  void InitializeFusionModel() {
    const auto& test_case = GetParam();
    const auto element_type = test_case.fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    const auto qnn_type = test_case.fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
    for (auto* value : {&x0_, &x1_, &x2_, &sequence_, &y_}) {
      value->elem_type = element_type;
    }
    position_value_.value.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    position_value_.int64_data[0] = -1;
    position_.initializer_value = &position_value_.value;
    initializer_value_.value.elem_type = element_type;
    initializer_value_.value.shape = {2, 3};
    x1_.initializer_value = &initializer_value_.value;
    if (test_case.element_count == 1) {
      graph_.nodes[0].inputs.resize(1);
      graph_.inputs = {&x0_};
      graph_.initializers = {&position_};
    }
    if (!test_case.graph_output) {
      graph_.outputs.clear();
    } else {
      outputs_.names = {"y"};
      outputs_.indices = {{"y", 0}};
    }
    inputs_.names = {"x0"};
    inputs_.indices = {{"x0", 0}};
    sequence_.producer = &graph_.nodes[0];
    sequence_.consumers = {&graph_.nodes[1]};
    y_.producer = &graph_.nodes[1];
    for (const auto& node : graph_.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    graph_emitter_ = backend_->Get()->CreateGraphEmitter();
    ASSERT_TRUE(wrapper_->CreateQnnGraph(*graph_emitter_, reinterpret_cast<Qnn_ContextHandle_t>(&graph_),
                                         "sequence_at_validation"));
    ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
        "x0", QNN_TENSOR_TYPE_APP_WRITE, qnn_type, qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{2, 3})));
    if (test_case.element_count > 1) {
      // Simulate a tensor registered by an upstream producer in the same QNN partition.
      ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
          "x2", QNN_TENSOR_TYPE_NATIVE, qnn_type, qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{2, 3})));
    }
  }

  void CheckValidationConfiguration(const std::vector<SequenceAtOpMetadata>& operations) {
    const auto& test_case = GetParam();
    const auto dtype = test_case.fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
    for (const auto& operation : operations) {
      EXPECT_FALSE(operation.name.empty());
      EXPECT_EQ(operation.package, QNN_OP_PACKAGE_NAME_QTI_AISW);
    }
    size_t index = 0;
    for (; index < test_case.element_count && index < operations.size(); ++index) {
      const auto& reshape = operations[index];
      EXPECT_EQ(reshape.type, QNN_OP_RESHAPE);
      ASSERT_EQ(reshape.inputs.size(), 1u);
      ASSERT_EQ(reshape.outputs.size(), 1u);
      EXPECT_EQ(reshape.inputs[0].name, "x" + std::to_string(index));
      EXPECT_FALSE(reshape.outputs[0].name.empty());
      EXPECT_NE(reshape.outputs[0].name, reshape.inputs[0].name);
      EXPECT_TRUE(reshape.params.empty());
      EXPECT_EQ(reshape.inputs[0].dims, (std::vector<uint32_t>{2, 3}));
      const auto input_type = index == 0 ? QNN_TENSOR_TYPE_APP_WRITE
                                         : (index == 1 ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(reshape.inputs[0].type, input_type);
      EXPECT_EQ(reshape.inputs[0].data_type, dtype);
      EXPECT_EQ(reshape.outputs[0].dims, (std::vector<uint32_t>{1, 2, 3}));
      EXPECT_EQ(reshape.outputs[0].type, QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(reshape.outputs[0].data_type, dtype);
    }
    if (index == operations.size()) return;
    if (test_case.element_count > 1) {
      const auto& concat = operations[index++];
      EXPECT_EQ(concat.type, QNN_OP_CONCAT);
      ASSERT_EQ(concat.inputs.size(), test_case.element_count);
      for (size_t i = 0; i < concat.inputs.size(); ++i) {
        const auto& input = concat.inputs[i];
        EXPECT_EQ(input, operations[i].outputs[0]);
        EXPECT_EQ(input.dims, (std::vector<uint32_t>{1, 2, 3}));
        EXPECT_EQ(input.type, QNN_TENSOR_TYPE_NATIVE);
        EXPECT_EQ(input.data_type, dtype);
      }
      ASSERT_EQ(concat.outputs.size(), 1u);
      EXPECT_EQ(concat.outputs[0].dims, (std::vector<uint32_t>{3, 2, 3}));
      EXPECT_EQ(concat.outputs[0].type, QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(concat.outputs[0].data_type, dtype);
      ASSERT_EQ(concat.params.size(), 1u);
      EXPECT_EQ(concat.params[0].name, QNN_OP_CONCAT_PARAM_AXIS);
      EXPECT_EQ(concat.params[0].type, QNN_PARAMTYPE_SCALAR);
      EXPECT_EQ(concat.params[0].scalar_type, QNN_DATATYPE_UINT_32);
      EXPECT_EQ(concat.params[0].scalar_value, 0);
    }
    if (index == operations.size()) return;
    const auto& gather = operations[index++];
    EXPECT_EQ(gather.type, QNN_OP_GATHER);
    ASSERT_EQ(gather.inputs.size(), 2u);
    EXPECT_EQ(gather.inputs[0], operations[index - 2].outputs[0]);
    EXPECT_EQ(gather.inputs[0].dims,
              (std::vector<uint32_t>{static_cast<uint32_t>(test_case.element_count), 2, 3}));
    EXPECT_EQ(gather.inputs[0].type, QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(gather.inputs[0].data_type, dtype);
    EXPECT_EQ(gather.inputs[1].dims, (std::vector<uint32_t>{1}));
    EXPECT_EQ(gather.inputs[1].type, QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(gather.inputs[1].data_type, QNN_DATATYPE_INT_32);
    EXPECT_EQ(gather.normalized_position, static_cast<int32_t>(test_case.element_count - 1));
    ASSERT_EQ(gather.outputs.size(), 1u);
    EXPECT_EQ(gather.outputs[0].dims, (std::vector<uint32_t>{1, 2, 3}));
    EXPECT_EQ(gather.outputs[0].type, QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(gather.outputs[0].data_type, dtype);
    ASSERT_EQ(gather.params.size(), 1u);
    EXPECT_EQ(gather.params[0].name, QNN_OP_GATHER_PARAM_AXIS);
    EXPECT_EQ(gather.params[0].type, QNN_PARAMTYPE_SCALAR);
    EXPECT_EQ(gather.params[0].scalar_type, QNN_DATATYPE_INT_32);
    EXPECT_EQ(gather.params[0].scalar_value, 0);
    if (index == operations.size()) return;
    const auto& output_reshape = operations[index++];
    EXPECT_EQ(output_reshape.type, QNN_OP_RESHAPE);
    ASSERT_EQ(output_reshape.inputs.size(), 1u);
    EXPECT_EQ(output_reshape.inputs[0], gather.outputs[0]);
    EXPECT_EQ(output_reshape.inputs[0].dims, (std::vector<uint32_t>{1, 2, 3}));
    EXPECT_EQ(output_reshape.inputs[0].type, QNN_TENSOR_TYPE_NATIVE);
    ASSERT_EQ(output_reshape.outputs.size(), 1u);
    EXPECT_EQ(output_reshape.outputs[0].name, "y");
    EXPECT_TRUE(output_reshape.params.empty());
    EXPECT_EQ(output_reshape.outputs[0].dims, (std::vector<uint32_t>{2, 3}));
    EXPECT_EQ(output_reshape.outputs[0].type,
              test_case.graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(output_reshape.outputs[0].data_type, dtype);
    EXPECT_EQ(index, operations.size());
  }

  void CheckParameterRollback() {
    sequence_at_validation_state.reject_operation = 0;
    for (bool concat : {true, false}) {
      Qnn_Scalar_t replacement_axis = QNN_SCALAR_INIT;
      replacement_axis.dataType = concat ? QNN_DATATYPE_UINT_32 : QNN_DATATYPE_INT_32;
      replacement_axis.uint32Value = 1;
      qnn::QnnParamWrapper replacement(concat ? 0 : 1, concat ? "construct_concat" : "at",
                                       concat ? QNN_OP_CONCAT_PARAM_AXIS : QNN_OP_GATHER_PARAM_AXIS,
                                       replacement_axis);
      const std::string key = replacement.GetParamTensorName();
      ASSERT_TRUE(wrapper_->AddParamWrapper(std::move(replacement)));
      ASSERT_TRUE(wrapper_->CreateQnnNode("check_rollback", QNN_OP_PACKAGE_NAME_QTI_AISW,
                                          concat ? QNN_OP_CONCAT : QNN_OP_GATHER,
                                          {}, {}, {key}, true));
      const auto& params = sequence_at_validation_state.operations.back().params;
      ASSERT_EQ(params.size(), 1u);
      EXPECT_EQ(params[0].scalar_value, 1);
    }
  }

  FakeValueInfo x0_{"x0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo x1_{"x1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo x2_{"x2", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo sequence_{"sequence", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo position_{"position", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  SequenceInitializerValue position_value_;
  SequenceInitializerValue initializer_value_;
  FakeGraph graph_{{
                       {"construct", "SequenceConstruct", "", 11, {&x0_, &x1_, &x2_}, {&sequence_}, {}, 0},
                       {"at", "SequenceAt", "", 11, {&sequence_, &position_}, {&y_}, {}, 1},
                   },
                   {&x0_, &x2_},
                   {&y_},
                   {&position_, &x1_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::IGraphEmitter> graph_emitter_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
};

TEST_P(QnnUnit_SequenceAtFusionValidationTest, ValidatesCompleteLoweringAndRollsBackRejection) {
  const auto& test_case = GetParam();
  sequence_at_validation_state.reject_operation = test_case.reject_operation;
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  const size_t preexisting_count = wrapper_->GetModelTensorsMap().size();
  std::unique_ptr<qnn::IQnnNodeGroup> group;
  {
    qnn::QnnModelWrapper::FusionValidationGuard guard(*wrapper_);
    group = qnn::SequenceAtFusion::TryFusion(*wrapper_, *node_units_[0], node_unit_map_, {}, logger_);
    if (group) guard.Commit();
  }
  const size_t operation_count = test_case.element_count == 1 ? 3 : test_case.element_count + 3;
  EXPECT_EQ(sequence_at_validation_state.operations.size(),
            test_case.reject_operation ? test_case.reject_operation : operation_count);
  ASSERT_NO_FATAL_FAILURE(CheckValidationConfiguration(sequence_at_validation_state.operations));
  EXPECT_EQ(sequence_at_validation_state.graph_add_calls, 0u);
  EXPECT_TRUE(sequence_at_validation_state.emitted.empty());
  EXPECT_EQ(sequence_at_validation_state.tensor_create_calls, 0u);
  EXPECT_FALSE(wrapper_->ComposeQnnGraph());
  ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("x0"));
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("x0").GetTensorDims(), (std::vector<uint32_t>{2, 3}));
  if (test_case.reject_operation) {
    EXPECT_EQ(group, nullptr);
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), preexisting_count);
    ASSERT_NO_FATAL_FAILURE(CheckParameterRollback());
    return;
  }
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->GetTargetNodeUnit(), node_units_[1].get());
  // Reset generated names at the same phase boundary as model compilation.
  qnn::utils::UniqueNameGenerator().Reset();
  ASSERT_TRUE(group->AddToModelBuilder(*wrapper_, logger_).IsOK());
  ASSERT_TRUE(wrapper_->ComposeQnnGraph());
  EXPECT_EQ(sequence_at_validation_state.graph_add_calls, operation_count);
  const auto& validated = sequence_at_validation_state.operations;
  const auto& emitted = sequence_at_validation_state.emitted;
  ASSERT_EQ(emitted.size(), operation_count);
  ASSERT_EQ(emitted.size(), validated.size());
  for (size_t i = 0; i < validated.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(emitted[i].name, validated[i].name);
    EXPECT_EQ(emitted[i].package, validated[i].package);
    EXPECT_EQ(emitted[i].type, validated[i].type);
    EXPECT_EQ(emitted[i].inputs, validated[i].inputs);
    EXPECT_EQ(emitted[i].outputs, validated[i].outputs);
    EXPECT_EQ(emitted[i].params, validated[i].params);
    EXPECT_EQ(emitted[i].normalized_position, validated[i].normalized_position);
  }
  ASSERT_NO_FATAL_FAILURE(CheckValidationConfiguration(emitted));
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_SequenceAtValidation, QnnUnit_SequenceAtFusionValidationTest,
    ::testing::Values(SequenceAtValidationCase{"RejectFirstReshape", 1},
                      SequenceAtValidationCase{"RejectLaterReshape", 2},
                      SequenceAtValidationCase{"RejectConcat", 4},
                      SequenceAtValidationCase{"RejectGather", 5},
                      SequenceAtValidationCase{"RejectOutputReshape", 6},
                      SequenceAtValidationCase{"Accepted"},
                      SequenceAtValidationCase{"AcceptedSingleElement", 0, 1},
                      SequenceAtValidationCase{"AcceptedFp16", 0, 3, true},
                      SequenceAtValidationCase{"AcceptedInternalOutput", 0, 3, false, false}),
    [](const ::testing::TestParamInfo<SequenceAtValidationCase>& info) { return info.param.name; });

struct SequenceLengthTensorMetadata {
  Qnn_TensorType_t type;
  Qnn_DataType_t data_type;
  std::vector<uint32_t> dims;
  std::vector<uint8_t> data;

  bool operator==(const SequenceLengthTensorMetadata& other) const {
    return type == other.type && data_type == other.data_type && dims == other.dims && data == other.data;
  }
};

struct SequenceLengthOpMetadata {
  std::string type;
  std::vector<SequenceLengthTensorMetadata> inputs;
  std::vector<SequenceLengthTensorMetadata> outputs;
  SequenceLengthTensorMetadata axes{};
  Qnn_Scalar_t keep_dims = QNN_SCALAR_INIT;
  uint32_t param_count = 0;
};

struct SequenceLengthValidationState {
  size_t reject_operation = 0;
  size_t tensor_create_calls = 0;
  std::vector<SequenceLengthOpMetadata> validated;
  std::vector<SequenceLengthOpMetadata> emitted;
};

SequenceLengthValidationState sequence_length_validation_state;

SequenceLengthTensorMetadata CaptureSequenceLengthTensor(const Qnn_Tensor_t& tensor) {
  const auto* dims = qnn::GetQnnTensorDims(tensor);
  SequenceLengthTensorMetadata result{qnn::GetQnnTensorType(tensor), qnn::GetQnnTensorDataType(tensor), {dims, dims + qnn::GetQnnTensorRank(tensor)}, {}};
  if (result.type == QNN_TENSOR_TYPE_STATIC) {
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    EXPECT_NE(buffer.data, nullptr);
    if (buffer.data != nullptr) {
      const auto* bytes = static_cast<const uint8_t*>(buffer.data);
      result.data.assign(bytes, bytes + buffer.dataSize);
    }
  }
  return result;
}

SequenceLengthOpMetadata CaptureSequenceLengthOp(Qnn_OpConfig_t op_config) {
  SequenceLengthOpMetadata result;
  result.type = op_config.v1.typeName;
  for (uint32_t i = 0; i < op_config.v1.numOfInputs; ++i) {
    result.inputs.push_back(CaptureSequenceLengthTensor(op_config.v1.inputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfOutputs; ++i) {
    result.outputs.push_back(CaptureSequenceLengthTensor(op_config.v1.outputTensors[i]));
  }
  result.param_count = op_config.v1.numOfParams;
  for (uint32_t i = 0; i < op_config.v1.numOfParams; ++i) {
    const auto& param = op_config.v1.params[i];
    if (std::strcmp(param.name, QNN_OP_REDUCE_SUM_PARAM_AXES) == 0) {
      EXPECT_EQ(param.paramType, QNN_PARAMTYPE_TENSOR);
      if (param.paramType == QNN_PARAMTYPE_TENSOR) result.axes = CaptureSequenceLengthTensor(param.tensorParam);
    } else {
      EXPECT_STREQ(param.name, QNN_OP_REDUCE_SUM_PARAM_KEEP_DIMS);
      EXPECT_EQ(param.paramType, QNN_PARAMTYPE_SCALAR);
      if (param.paramType == QNN_PARAMTYPE_SCALAR) result.keep_dims = param.scalarParam;
    }
  }
  return result;
}

Qnn_ErrorHandle_t ValidateSequenceLengthOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = sequence_length_validation_state;
  state.validated.push_back(CaptureSequenceLengthOp(op_config));
  return state.validated.size() == state.reject_operation ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}

struct SequenceLengthValidationCase {
  const char* name;
  size_t reject_operation = 0;
  size_t element_count = 3;
  bool fp16 = false;
  bool graph_output = true;
};

class QnnUnit_SequenceLengthFusionValidationTest : public QnnUnit_NodeGroupTest,
                                                   public ::testing::WithParamInterface<SequenceLengthValidationCase> {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->initializer_value != nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** out) noexcept -> OrtStatus* {
      *out = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      return SequenceInitializerValue::GetTensorData(value, out);
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateSequenceLengthOp;
    backend_->QnnInterface().graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                              const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
      *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
      return QNN_SUCCESS;
    };
    backend_->QnnInterface().graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t op_config) -> Qnn_ErrorHandle_t {
      sequence_length_validation_state.emitted.push_back(CaptureSequenceLengthOp(op_config));
      return QNN_SUCCESS;
    };
    backend_->QnnInterface().tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
      ++sequence_length_validation_state.tensor_create_calls;
      return QNN_SUCCESS;
    };
    sequence_length_validation_state = {};
  }

  void InitializeFusionModel() {
    const auto& test_case = GetParam();
    const auto element_type = test_case.fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    const auto qnn_type = test_case.fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
    for (auto* value : {&x0_, &x1_, &x2_, &sequence_}) value->elem_type = element_type;
    initializer_value_.value.elem_type = element_type;
    initializer_value_.value.shape = {2, 3};
    x1_.initializer_value = &initializer_value_.value;
    if (test_case.element_count == 1) {
      graph_.nodes[0].inputs.resize(1);
      graph_.inputs = {&x0_};
      graph_.initializers.clear();
    }
    if (!test_case.graph_output) {
      graph_.outputs.clear();
    } else {
      outputs_.names = {"y"};
      outputs_.indices = {{"y", 0}};
    }
    inputs_.names = {"x0"};
    inputs_.indices = {{"x0", 0}};
    sequence_.producer = &graph_.nodes[0];
    sequence_.consumers = {&graph_.nodes[1]};
    y_.producer = &graph_.nodes[1];
    for (const auto& node : graph_.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    graph_emitter_ = backend_->Get()->CreateGraphEmitter();
    ASSERT_TRUE(wrapper_->CreateQnnGraph(*graph_emitter_, reinterpret_cast<Qnn_ContextHandle_t>(&graph_),
                                         "sequence_length_validation"));
    ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
        "x0", QNN_TENSOR_TYPE_APP_WRITE, qnn_type, qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{2, 3})));
    if (test_case.element_count > 1) {
      // Preserve an input wrapper supplied by an upstream QNN producer.
      ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
          "x2", QNN_TENSOR_TYPE_NATIVE, qnn_type, qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{2, 3})));
    }
  }

  void CheckValidationConfiguration() {
    const auto& test_case = GetParam();
    const auto dtype = test_case.fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
    std::vector<std::string> expected_types =
        test_case.element_count == 1
            ? std::vector<std::string>{QNN_OP_REDUCE_SUM, QNN_OP_RESHAPE, QNN_OP_ELEMENT_WISE_MULTIPLY,
                                       QNN_OP_CAST, QNN_OP_ELEMENT_WISE_ADD}
            : std::vector<std::string>{QNN_OP_REDUCE_SUM, QNN_OP_REDUCE_SUM, QNN_OP_ELEMENT_WISE_ADD,
                                       QNN_OP_REDUCE_SUM, QNN_OP_ELEMENT_WISE_ADD, QNN_OP_RESHAPE,
                                       QNN_OP_ELEMENT_WISE_MULTIPLY, QNN_OP_CAST, QNN_OP_ELEMENT_WISE_ADD};
    const size_t final_add_index = expected_types.size() - 1;
    if (test_case.graph_output) expected_types.push_back(QNN_OP_CAST);
    const auto& operations = sequence_length_validation_state.validated;
    ASSERT_EQ(operations.size(), test_case.reject_operation ? test_case.reject_operation : expected_types.size());
    size_t element = 0;
    for (size_t i = 0; i < operations.size(); ++i) {
      const auto& op = operations[i];
      SCOPED_TRACE(i);
      EXPECT_EQ(op.type, expected_types[i]);
      ASSERT_EQ(op.outputs.size(), 1u);
      const bool final_add = i == final_add_index;
      const bool output_cast = test_case.graph_output && i == final_add_index + 1;
      EXPECT_EQ(op.outputs[0].type,
                output_cast ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
      const auto native_output_dtype = final_add || op.type == QNN_OP_CAST ? QNN_DATATYPE_INT_32 : dtype;
      EXPECT_EQ(op.outputs[0].data_type, output_cast ? QNN_DATATYPE_INT_64 : native_output_dtype);
      const bool reduction = op.type == QNN_OP_REDUCE_SUM;
      const bool accumulation = op.type == QNN_OP_ELEMENT_WISE_ADD && !final_add;
      EXPECT_EQ(op.outputs[0].dims, reduction || accumulation ? (std::vector<uint32_t>{1, 1})
                                                              : (std::vector<uint32_t>{1}));
      EXPECT_EQ(op.param_count, reduction ? 2u : 0u);
      ASSERT_EQ(op.inputs.size(), reduction || op.type == QNN_OP_RESHAPE || op.type == QNN_OP_CAST ? 1u : 2u);
      if (reduction) {
        EXPECT_EQ(op.inputs[0].type, element == 0 ? QNN_TENSOR_TYPE_APP_WRITE
                                                  : (element == 1 ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_NATIVE));
        EXPECT_EQ(op.inputs[0].data_type, dtype);
        EXPECT_EQ(op.inputs[0].dims, (std::vector<uint32_t>{2, 3}));
        EXPECT_EQ(op.axes.type, QNN_TENSOR_TYPE_STATIC);
        EXPECT_EQ(op.axes.data_type, QNN_DATATYPE_UINT_32);
        EXPECT_EQ(op.axes.dims, (std::vector<uint32_t>{2}));
        ASSERT_EQ(op.axes.data.size(), 2 * sizeof(uint32_t));
        std::array<uint32_t, 2> axes{};
        std::memcpy(axes.data(), op.axes.data.data(), op.axes.data.size());
        EXPECT_EQ(axes, (std::array<uint32_t, 2>{0, 1}));
        EXPECT_EQ(op.keep_dims.dataType, QNN_DATATYPE_BOOL_8);
        EXPECT_EQ(op.keep_dims.bool8Value, 1);
        ++element;
      } else {
        EXPECT_EQ(op.inputs[0].type, QNN_TENSOR_TYPE_NATIVE);
        EXPECT_EQ(op.inputs[0].data_type, final_add || output_cast ? QNN_DATATYPE_INT_32 : dtype);
        EXPECT_EQ(op.inputs[0].dims, accumulation || op.type == QNN_OP_RESHAPE
                                         ? (std::vector<uint32_t>{1, 1})
                                         : (std::vector<uint32_t>{1}));
        if (accumulation) {
          EXPECT_EQ(op.inputs[1], op.inputs[0]);
        } else if (op.type == QNN_OP_ELEMENT_WISE_MULTIPLY) {
          EXPECT_EQ(op.inputs[1].type, QNN_TENSOR_TYPE_STATIC);
          EXPECT_EQ(op.inputs[1].data_type, dtype);
          EXPECT_EQ(op.inputs[1].dims, (std::vector<uint32_t>{1}));
          EXPECT_EQ(op.inputs[1].data, (std::vector<uint8_t>(test_case.fp16 ? 2 : 4, 0)));
        } else if (final_add) {
          EXPECT_EQ(op.inputs[1].type, QNN_TENSOR_TYPE_STATIC);
          EXPECT_EQ(op.inputs[1].data_type, QNN_DATATYPE_INT_32);
          EXPECT_EQ(op.inputs[1].dims, (std::vector<uint32_t>{1}));
          ASSERT_EQ(op.inputs[1].data.size(), sizeof(int32_t));
          int32_t length = 0;
          std::memcpy(&length, op.inputs[1].data.data(), sizeof(length));
          EXPECT_EQ(length, static_cast<int32_t>(test_case.element_count));
        }
      }
    }
  }

  void CheckParameterRollback() {
    sequence_length_validation_state.reject_operation = 0;
    qnn::QnnParamWrapper axes(0, "construct", QNN_OP_REDUCE_SUM_PARAM_AXES,
                              std::vector<uint32_t>{1}, std::vector<uint32_t>{1});
    const std::string axes_name = axes.GetParamTensorName();
    ASSERT_TRUE(wrapper_->AddParamWrapper(std::move(axes)));
    Qnn_Scalar_t keep_dims = QNN_SCALAR_INIT;
    keep_dims.dataType = QNN_DATATYPE_BOOL_8;
    keep_dims.bool8Value = 0;
    qnn::QnnParamWrapper keep_dims_param(0, "construct", QNN_OP_REDUCE_SUM_PARAM_KEEP_DIMS, keep_dims);
    const std::string keep_dims_name = keep_dims_param.GetParamTensorName();
    ASSERT_TRUE(wrapper_->AddParamWrapper(std::move(keep_dims_param)));
    ASSERT_TRUE(wrapper_->CreateQnnNode("check_length_rollback", QNN_OP_PACKAGE_NAME_QTI_AISW,
                                        QNN_OP_REDUCE_SUM, {}, {}, {axes_name, keep_dims_name}, true));
    const auto& op = sequence_length_validation_state.validated.back();
    EXPECT_EQ(op.axes.dims, (std::vector<uint32_t>{1}));
    ASSERT_EQ(op.axes.data.size(), sizeof(uint32_t));
    uint32_t axis = 0;
    std::memcpy(&axis, op.axes.data.data(), sizeof(axis));
    EXPECT_EQ(axis, 1u);
    EXPECT_EQ(op.keep_dims.dataType, QNN_DATATYPE_BOOL_8);
    EXPECT_EQ(op.keep_dims.bool8Value, 0);
  }

  FakeValueInfo x0_{"x0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo x1_{"x1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo x2_{"x2", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo sequence_{"sequence", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {}};
  SequenceInitializerValue initializer_value_;
  FakeGraph graph_{{
                       {"construct", "SequenceConstruct", "", 11, {&x0_, &x1_, &x2_}, {&sequence_}, {}, 0},
                       {"length", "SequenceLength", "", 11, {&sequence_}, {&y_}, {}, 1},
                   },
                   {&x0_, &x2_},
                   {&y_},
                   {&x1_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::IGraphEmitter> graph_emitter_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
};

TEST_P(QnnUnit_SequenceLengthFusionValidationTest, ValidatesEmittedGraphAndRollsBackRejection) {
  const auto& test_case = GetParam();
  auto& state = sequence_length_validation_state;
  state.reject_operation = test_case.reject_operation;
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  std::unordered_map<std::string, SequenceLengthTensorMetadata> preexisting;
  for (const auto& entry : wrapper_->GetModelTensorsMap()) {
    preexisting.emplace(entry.first, CaptureSequenceLengthTensor(entry.second.GetQnnTensor()));
  }
  std::unique_ptr<qnn::IQnnNodeGroup> group;
  {
    qnn::QnnModelWrapper::FusionValidationGuard guard(*wrapper_);
    group = qnn::SequenceLengthFusion::TryFusion(*wrapper_, *node_units_[0], node_unit_map_, {}, logger_);
    if (group) guard.Commit();
  }
  ASSERT_NO_FATAL_FAILURE(CheckValidationConfiguration());
  EXPECT_EQ(state.tensor_create_calls, 0u);
  EXPECT_TRUE(state.emitted.empty());
  EXPECT_FALSE(wrapper_->ComposeQnnGraph());
  for (const auto& entry : preexisting) {
    ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist(entry.first));
    EXPECT_EQ(CaptureSequenceLengthTensor(wrapper_->GetQnnTensorWrapper(entry.first).GetQnnTensor()), entry.second);
  }
  if (test_case.reject_operation) {
    EXPECT_EQ(group, nullptr);
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), preexisting.size());
    ASSERT_NO_FATAL_FAILURE(CheckParameterRollback());
    return;
  }
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->GetTargetNodeUnit(), node_units_[1].get());
  ASSERT_EQ(group->GetNodeUnits().size(), 2u);
  EXPECT_EQ(group->GetNodeUnits()[0], node_units_[0].get());
  EXPECT_EQ(group->GetNodeUnits()[1], node_units_[1].get());
  ASSERT_TRUE(group->AddToModelBuilder(*wrapper_, logger_).IsOK());
  ASSERT_TRUE(wrapper_->ComposeQnnGraph());
  ASSERT_EQ(state.emitted.size(), state.validated.size());
  for (size_t i = 0; i < state.validated.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& validated = state.validated[i];
    const auto& emitted = state.emitted[i];
    EXPECT_EQ(emitted.type, validated.type);
    EXPECT_EQ(emitted.inputs, validated.inputs);
    EXPECT_EQ(emitted.outputs, validated.outputs);
    EXPECT_EQ(emitted.axes, validated.axes);
    EXPECT_EQ(emitted.param_count, validated.param_count);
    if (validated.type == QNN_OP_REDUCE_SUM) {
      EXPECT_EQ(emitted.keep_dims.dataType, validated.keep_dims.dataType);
      EXPECT_EQ(emitted.keep_dims.bool8Value, validated.keep_dims.bool8Value);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_SequenceLengthValidation, QnnUnit_SequenceLengthFusionValidationTest,
    ::testing::Values(SequenceLengthValidationCase{"RejectFirstReduce", 1},
                      SequenceLengthValidationCase{"RejectSecondReduce", 2},
                      SequenceLengthValidationCase{"RejectFirstAccumulation", 3},
                      SequenceLengthValidationCase{"RejectThirdReduce", 4},
                      SequenceLengthValidationCase{"RejectLaterAccumulation", 5},
                      SequenceLengthValidationCase{"RejectReshape", 6},
                      SequenceLengthValidationCase{"RejectMultiply", 7},
                      SequenceLengthValidationCase{"RejectCast", 8},
                      SequenceLengthValidationCase{"RejectOutputAdd", 9},
                      SequenceLengthValidationCase{"RejectOutputCast", 10},
                      SequenceLengthValidationCase{"Accepted"},
                      SequenceLengthValidationCase{"AcceptedSingleElement", 0, 1},
                      SequenceLengthValidationCase{"AcceptedFp16", 0, 3, true},
                      SequenceLengthValidationCase{"AcceptedInternalOutput", 0, 3, false, false}),
    [](const ::testing::TestParamInfo<SequenceLengthValidationCase>& info) { return info.param.name; });

// An op package routed to an op type that has native fusions: the package is tried first, and a rejection
// falls through to the native fusions instead of replacing them.
class QnnUnit_UdoNativeFusionTest : public QnnUnit_NodeGroupFusionValidationTest {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupFusionValidationTest::SetUp();
    // The package candidate adds the Reshape shape initializers as static tensors.
    shape1_value_.dummy_name = "shape1";
    shape1_value_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    shape1_value_.shape = {6};
    shape2_value_.dummy_name = "shape2";
    shape2_value_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    shape2_value_.shape = {5};
    shape1_.initializer_value = &shape1_value_;
    shape2_.initializer_value = &shape2_value_;
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** path) noexcept -> OrtStatus* {
      *path = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      static constexpr std::array<int64_t, 6> kShape1{1, 2, 3, 4, 5, 6};
      static constexpr std::array<int64_t, 5> kShape2{2, 3, 5, 4, 6};
      const bool first = reinterpret_cast<const FakeOrtValue*>(value)->dummy_name == "shape1";
      *out = first ? static_cast<const void*>(kShape1.data()) : static_cast<const void*>(kShape2.data());
      return nullptr;
    };
    settings_.udo_packages["Reshape"] = {"TestPackage"};
  }

  FakeOrtValue shape1_value_;
  FakeOrtValue shape2_value_;
};

TEST_F(QnnUnit_UdoNativeFusionTest, RejectedPackageFallsThroughToNativeFusion) {
  fusion_validation_state.reject_package = "TestPackage";
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());

  // reshape1 tried the package first; reshape2 was then absorbed by the native fusion.
  ASSERT_FALSE(fusion_validation_state.packages.empty());
  EXPECT_EQ(fusion_validation_state.packages[0], "TestPackage");
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "Rank6ToRank5Fusion");
  // The rejected package candidate's tensors were rolled back: same tensors as the plain native fusion.
  EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 5u);
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("shape1"));
}

TEST_F(QnnUnit_UdoNativeFusionTest, AcceptedPackageTakesPrecedenceOverNativeFusion) {
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());

  ASSERT_EQ(groups_.size(), 3u);
  EXPECT_EQ(groups_[0]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[0]->GetTargetNodeUnit(), node_units_[0].get());
  EXPECT_EQ(groups_[1]->Type(), "OrtNodeUnit");
  EXPECT_EQ(groups_[2]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[2]->GetTargetNodeUnit(), node_units_[2].get());
}

// ---------------------------------------------------------------------------
// UDO routing: per-session op_packages, package order, affinity, absent optional I/O.
// ---------------------------------------------------------------------------

struct UdoAttempt {
  std::string package;
  std::vector<std::string> input_names;
  std::vector<Qnn_DataType_t> input_types;
  std::vector<std::string> output_names;
  std::vector<Qnn_TensorType_t> input_tensor_types;
  std::vector<Qnn_TensorType_t> output_tensor_types;
};

struct UdoValidationState {
  std::unordered_set<std::string> rejected_packages;
  std::vector<UdoAttempt> attempts;
};

UdoValidationState udo_validation_state;

Qnn_ErrorHandle_t ValidateUdoOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = udo_validation_state;
  UdoAttempt attempt{op_config.v1.packageName, {}, {}, {}, {}, {}};
  for (uint32_t i = 0; i < op_config.v1.numOfInputs; ++i) {
    attempt.input_names.emplace_back(qnn::GetQnnTensorName(op_config.v1.inputTensors[i]));
    attempt.input_types.push_back(qnn::GetQnnTensorDataType(op_config.v1.inputTensors[i]));
    attempt.input_tensor_types.push_back(qnn::GetQnnTensorType(op_config.v1.inputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfOutputs; ++i) {
    attempt.output_names.emplace_back(qnn::GetQnnTensorName(op_config.v1.outputTensors[i]));
    attempt.output_tensor_types.push_back(qnn::GetQnnTensorType(op_config.v1.outputTensors[i]));
  }
  const bool reject = state.rejected_packages.count(attempt.package) != 0;
  state.attempts.push_back(std::move(attempt));
  return reject ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}

// DQ -> MyOp (custom domain) -> Q, with an optional standalone graph for absent-slot cases.
class QnnUnit_UdoTest : public QnnUnit_NodeGroupTest {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    udo_validation_state = {};
    settings_.udo_packages["MyOp"] = {"TestPackage"};
    // UnpackInitializerData resolves external data relative to the model path.
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** path) noexcept -> OrtStatus* {
      *path = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      *out = &reinterpret_cast<const FakeOrtValue*>(value)->float_data;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->initializer_value != nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeValueInfo*>(vi)->name;
      *out = name == "y" || name == "out";
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateUdoOp;

    scale_.initializer_value = &scale_value_;
    x_.consumers = {&qdq_graph_.nodes[0]};
    dq_x_.producer = &qdq_graph_.nodes[0];
    dq_x_.consumers = {&qdq_graph_.nodes[1]};
    op_y_.producer = &qdq_graph_.nodes[1];
    op_y_.consumers = {&qdq_graph_.nodes[2]};
    y_.producer = &qdq_graph_.nodes[2];
  }

  void GetGroups(FakeGraph& graph) {
    for (const auto& node : graph.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    for (const auto* value : graph.inputs) {
      inputs_.indices.emplace(value->name, inputs_.names.size());
      inputs_.names.push_back(value->name);
    }
    for (const auto* value : graph.outputs) {
      outputs_.indices.emplace(value->name, outputs_.names.size());
      outputs_.names.push_back(value->name);
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());
  }

  const qnn::IQnnNodeGroup* FindGroup(std::string_view type) const {
    for (const auto& group : groups_) {
      if (group->Type() == type) return group.get();
    }
    return nullptr;
  }

  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2}};
  FakeValueInfo dq_x_{"dq_x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo op_y_{"op_y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {2}};
  FakeValueInfo scale_{"scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  FakeOrtValue scale_value_{FakeOrtValue::MakeFloat(0.5f)};
  FakeGraph qdq_graph_{{
                           {"dq", "DequantizeLinear", "", 13, {&x_, &scale_}, {&dq_x_}, {}, 0},
                           {"my_op", "MyOp", "test.domain", 1, {&dq_x_}, {&op_y_}, {}, 1},
                           {"q", "QuantizeLinear", "", 13, {&op_y_, &scale_}, {&y_}, {}, 2},
                       },
                       {&x_},
                       {&y_},
                       {&scale_}};

  qnn::ModelSettings settings_;
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

TEST_F(QnnUnit_UdoTest, AdjacentDqQAreFusedIntoPackageNode) {
  ASSERT_NO_FATAL_FAILURE(GetGroups(qdq_graph_));
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(udo_validation_state.attempts[0].package, "TestPackage");
  EXPECT_EQ(udo_validation_state.attempts[0].input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(udo_validation_state.attempts[0].input_types, (std::vector<Qnn_DataType_t>{QNN_DATATYPE_UFIXED_POINT_8}));
  EXPECT_EQ(udo_validation_state.attempts[0].output_names, (std::vector<std::string>{"y"}));
  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "UDOQDQFusion");
  EXPECT_EQ(groups_[0]->GetNodeUnits().size(), 3u);
}

TEST_F(QnnUnit_UdoTest, RejectedPackageIsNotRoutedAndRollsBack) {
  udo_validation_state.rejected_packages = {"TestPackage"};
  ASSERT_NO_FATAL_FAILURE(GetGroups(qdq_graph_));
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(FindGroup("UDOQDQFusion"), nullptr);
  // The rejected candidate must not leave its quantized boundary tensors behind.
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("y"));
}

TEST_F(QnnUnit_UdoTest, AbsorbedQuantizeExcludedByAffinityIsNotRouted) {
  settings_.op_affinity.SeedDefaultIfAbsent("QuantizeLinear", qnn::QnnBackendType::CPU);
  ASSERT_NO_FATAL_FAILURE(GetGroups(qdq_graph_));
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  EXPECT_EQ(FindGroup("UDOQDQFusion"), nullptr);
  EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("y"));
}

TEST_F(QnnUnit_UdoTest, TargetExcludedByAffinityIsNotRouted) {
  settings_.op_affinity.SeedDefaultIfAbsent("MyOp", qnn::QnnBackendType::CPU);
  ASSERT_NO_FATAL_FAILURE(GetGroups(qdq_graph_));
  EXPECT_EQ(FindGroup("UDOQDQFusion"), nullptr);
}

TEST_F(QnnUnit_UdoTest, SessionWithoutPackagesDoesNotRoute) {
  settings_.udo_packages.clear();
  ASSERT_NO_FATAL_FAILURE(GetGroups(qdq_graph_));
  EXPECT_TRUE(udo_validation_state.attempts.empty());
  EXPECT_EQ(FindGroup("UDOQDQFusion"), nullptr);
}

TEST_F(QnnUnit_UdoTest, PackagesAreTriedInSessionOrder) {
  settings_.udo_packages["MyOp"] = {"Preferred", "Fallback"};
  udo_validation_state.rejected_packages = {"Preferred"};
  ASSERT_NO_FATAL_FAILURE(GetGroups(qdq_graph_));
  ASSERT_EQ(udo_validation_state.attempts.size(), 2u);
  EXPECT_EQ(udo_validation_state.attempts[0].package, "Preferred");
  EXPECT_EQ(udo_validation_state.attempts[1].package, "Fallback");
  EXPECT_NE(FindGroup("UDOQDQFusion"), nullptr);
}

TEST_F(QnnUnit_UdoTest, AbsentOptionalIoBecomesNullTensorInPlace) {
  FakeValueInfo in0{"in0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo in2{"in2", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo out0{"out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeValueInfo out2{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2}};
  FakeGraph graph{{{"my_op", "MyOp", "test.domain", 1, {&in0, nullptr, &in2, nullptr}, {&out0, nullptr, &out2, nullptr}, {}, 0}},
                  {&in0, &in2},
                  {&out0, &out2},
                  {}};
  in0.consumers = {&graph.nodes[0]};
  in2.consumers = {&graph.nodes[0]};
  out0.producer = &graph.nodes[0];
  out2.producer = &graph.nodes[0];
  ASSERT_NO_FATAL_FAILURE(GetGroups(graph));
  ASSERT_EQ(udo_validation_state.attempts.size(), 1u);
  const UdoAttempt& attempt = udo_validation_state.attempts[0];

  // A trailing "" slot is passed through as NULL too; the tensor count follows the ONNX node.
  constexpr Qnn_TensorType_t kNull = QNN_TENSOR_TYPE_NULL;
  ASSERT_EQ(attempt.input_names.size(), 4u);
  EXPECT_EQ(attempt.input_names[0], "in0");
  EXPECT_EQ(attempt.input_names[2], "in2");
  EXPECT_EQ(attempt.input_tensor_types,
            (std::vector<Qnn_TensorType_t>{QNN_TENSOR_TYPE_APP_WRITE, kNull, QNN_TENSOR_TYPE_APP_WRITE, kNull}));

  ASSERT_EQ(attempt.output_names.size(), 4u);
  EXPECT_EQ(attempt.output_names[0], "out");
  EXPECT_EQ(attempt.output_names[2], "y");
  EXPECT_EQ(attempt.output_tensor_types,
            (std::vector<Qnn_TensorType_t>{QNN_TENSOR_TYPE_APP_READ, kNull, QNN_TENSOR_TYPE_APP_READ, kNull}));

  ASSERT_EQ(groups_.size(), 1u);
  EXPECT_EQ(groups_[0]->Type(), "UDOQDQFusion");
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
