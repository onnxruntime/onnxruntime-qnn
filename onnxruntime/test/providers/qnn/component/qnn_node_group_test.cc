// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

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

// ---------------------------------------------------------------------------
// HTP v68 float gate in QnnNodeUnitWrapper::IsSupported.
//
// Conv and BatchNormalization override IsOpSupported without delegating to BaseOpBuilder::IsOpSupported, so
// the check in BaseOpBuilder::ProcessDataTypes never sees them. These tests drive the real dispatch path
// (GetQnnNodeGroups -> QnnNodeUnitWrapper::IsSupported) and assert the gate rejects before the op builder runs:
// a builder-level rejection would have issued at least one backendValidateOpConfig call.
// ---------------------------------------------------------------------------
constexpr const char* kV68FloatRejection = "HTP v68";

int v68_gate_validate_calls = 0;

Qnn_ErrorHandle_t CountValidateCalls(Qnn_BackendHandle_t, Qnn_OpConfig_t) {
  ++v68_gate_validate_calls;
  return QNN_SUCCESS;
}

class QnnUnit_NodeGroupV68FloatGateTest : public QnnUnit_NodeGroupTest {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    // Every graph initializer in these tests is a constant initializer.
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo*, bool* out) noexcept -> OrtStatus* {
      *out = true;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = CountValidateCalls;
    v68_gate_validate_calls = 0;

    // Stubs required when an op builder calls UnpackInitializerData to read
    // scale/zero-point/weight bytes (e.g. QLinearConvOpBuilder::CreateOrValidate).
    // Graph_GetModelPath is called first to form the base path for external data;
    // fake graphs have no on-disk model so return an empty path.
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** out) noexcept -> OrtStatus* {
      static const ORTCHAR_T kEmpty[] = ORT_TSTR("");
      *out = kEmpty;
      return nullptr;
    };
    // ValueInfo_GetExternalInitializerInfo: no external-data initializers in fake graphs.
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    // GetTensorData: const counterpart of GetTensorMutableData; decodes a FakeOrtValue
    // data pointer so CASE_UNPACK in utils::UnpackInitializerData can memcpy the bytes.
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* v, const void** out) noexcept -> OrtStatus* {
      const auto* fov = reinterpret_cast<const FakeOrtValue*>(v);
      switch (fov->elem_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
          *out = fov->float_values.empty() ? static_cast<const void*>(&fov->float_data)
                                           : static_cast<const void*>(fov->float_values.data());
          break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
          *out = fov->uint8_values.empty() ? static_cast<const void*>(fov->int_bytes)
                                           : static_cast<const void*>(fov->uint8_values.data());
          break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
          *out = fov->int_bytes;
          break;
        default:
          *out = &fov->double_data;
          break;
      }
      return nullptr;
    };

    inputs_.names = {"x"};
    inputs_.indices = {{"x", 0}};
    outputs_.names = {"y"};
    outputs_.indices = {{"y", 0}};
  }

  // Builds a single-node graph `x (+ initializers) -> op_type -> y`, groups it through GetQnnNodeGroups, and
  // returns the IsSupported status of the resulting QnnNodeUnitWrapper.
  Ort::Status RunSingleNodeIsSupported(const std::string& op_type,
                                       std::vector<FakeValueInfo*> initializers,
                                       QnnHtpDevice_Arch_t htp_arch) {
    backend_->HtpArch() = htp_arch;

    std::vector<FakeValueInfo*> node_inputs{&x_};
    node_inputs.insert(node_inputs.end(), initializers.begin(), initializers.end());
    graph_ = std::make_unique<FakeGraph>(FakeGraph{{{"node", op_type, "", 13, node_inputs, {&y_}, {}, 0}},
                                                   {&x_},
                                                   {&y_},
                                                   std::move(initializers)});
    const FakeNode& node = graph_->nodes[0];
    x_.consumers = {&node};
    y_.producer = &node;

    node_unit_ = std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api);
    node_unit_map_ = {{node.AsNode(), node_unit_.get()}};
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_->AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);

    groups_.clear();
    Ort::Status status = qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, 1, logger_);
    EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_EQ(groups_.size(), 1u);
    if (groups_.size() != 1) {
      return Ort::Status("Unexpected node group count", ORT_EP_FAIL);
    }
    EXPECT_EQ(groups_[0]->Type(), "OrtNodeUnit");
    return groups_[0]->IsSupported(*wrapper_, logger_);
  }

  void ExpectRejectedByV68Gate(const Ort::Status& status) {
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos) << status.GetErrorMessage();
    EXPECT_EQ(v68_gate_validate_calls, 0) << "The op builder ran; the v68 gate must reject before dispatch.";
  }

  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4, 8, 8}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4, 8, 8}};
  std::unique_ptr<FakeGraph> graph_;
  std::unique_ptr<OrtNodeUnit> node_unit_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

// ConvOpBuilder::IsOpSupported never calls BaseOpBuilder::IsOpSupported.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, Conv_Fp32_RejectedBeforeOpBuilder) {
  FakeValueInfo w{"w", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 4, 3, 3}};
  y_.shape = {1, 4, 6, 6};
  ExpectRejectedByV68Gate(RunSingleNodeIsSupported("Conv", {&w}, QNN_HTP_DEVICE_ARCH_V68));
}

TEST_F(QnnUnit_NodeGroupV68FloatGateTest, Conv_Fp16_NotRejectedByV68Gate) {
  // HTP v68 supports FP16; the v68 gate only rejects FP32.
  x_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  y_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  FakeValueInfo w{"w", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {4, 4, 3, 3}};
  y_.shape = {1, 4, 6, 6};
  const Ort::Status status = RunSingleNodeIsSupported("Conv", {&w}, QNN_HTP_DEVICE_ARCH_V68);
  if (!status.IsOK()) {
    EXPECT_EQ(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos)
        << "v68 FP32 gate must not fire on FP16 Conv; got: " << status.GetErrorMessage();
  }
  EXPECT_GT(v68_gate_validate_calls, 0) << "The v68 gate blocked FP16 Conv; op builder must run.";
}

// BatchNormalizationOpBuilder::IsOpSupported calls ProcessDataTypes through its own override, not the base guard.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, BatchNormalization_Fp32_RejectedBeforeOpBuilder) {
  FakeValueInfo scale{"scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo bias{"bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo mean{"mean", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  FakeValueInfo var{"var", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  ExpectRejectedByV68Gate(
      RunSingleNodeIsSupported("BatchNormalization", {&scale, &bias, &mean, &var}, QNN_HTP_DEVICE_ARCH_V68));
}

// On V69 the gate must stay silent and dispatch must reach the op builder.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, Relu_Fp32_V69_ReachesOpBuilder) {
  const Ort::Status status = RunSingleNodeIsSupported("Relu", {}, QNN_HTP_DEVICE_ARCH_V69);
  if (!status.IsOK()) {
    EXPECT_EQ(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos) << status.GetErrorMessage();
  }
  EXPECT_GT(v68_gate_validate_calls, 0) << "The op builder must run when the HTP arch is not v68.";
}

// FP32 Conv weight is a compute tensor (conv_op_builder.cc registers it with its ONNX data type).
// Even when the primary activation is non-float, the gate must reject before the op builder runs.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, Conv_Fp32WeightInitializer_RejectedByV68Gate) {
  x_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  y_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  FakeValueInfo w{"w", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 4, 3, 3}};
  y_.shape = {1, 4, 6, 6};
  ExpectRejectedByV68Gate(RunSingleNodeIsSupported("Conv", {&w}, QNN_HTP_DEVICE_ARCH_V68));
}

// In the QDQ path (NHWC domain), a plain FP32 bias at index 2 is a legitimate static parameter:
// ProcessConvBias → QuantizeFloatBias converts it to QNN_DATATYPE_SFIXED_POINT_32 when activation
// and weight carry quant params from their DQ nodes. The gate must pass, and the bias tensor that
// lands in the model wrapper must be SFIXED_POINT_32.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, Conv_QdqNhwc_Fp32Bias_NotRejectedByV68Gate_BiasIsFixed32) {
  backend_->HtpArch() = QNN_HTP_DEVICE_ARCH_V68;

  // Override output check for this test: graph output is "y_q", not "y".
  ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
    *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y_q";
    return nullptr;
  };

  // ---- Data backing for all constant initializers ----
  FakeOrtValue x_scale_data = FakeOrtValue::MakeFloat(0.5f);
  FakeOrtValue x_zp_data = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 128);

  // INT8 weight {4, 1, 1, 1}: 4 bytes of zeros fit in FakeOrtValue::int_bytes (8 bytes).
  FakeOrtValue w_q_data;
  w_q_data.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  w_q_data.shape = {4, 1, 1, 1};
  // int_bytes is zero-initialised by default → 4 INT8 zero values.

  FakeOrtValue w_scale_data = FakeOrtValue::MakeFloat(0.1f);
  FakeOrtValue w_zp_data = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, 0);

  FakeOrtValue bias_data;
  bias_data.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  bias_data.shape = {4};
  bias_data.float_values = {0.0f, 0.0f, 0.0f, 0.0f};

  FakeOrtValue y_scale_data = FakeOrtValue::MakeFloat(0.5f);
  FakeOrtValue y_zp_data = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 128);

  // ---- Value infos ----
  // Graph input (activation, NHWC: N=1, H=8, W=8, C=1)
  FakeValueInfo x_q{"x_q", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {1, 8, 8, 1}};
  // DQ_x scale/zp
  FakeValueInfo x_scale{"x_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  x_scale.initializer_value = &x_scale_data;
  FakeValueInfo x_zp{"x_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  x_zp.initializer_value = &x_zp_data;
  // DQ_x output (intermediate float)
  FakeValueInfo x_fp{"x_fp", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 8, 8, 1}};

  // INT8 weight (NCHW: OC=4, IC=1, kH=1, kW=1); DQ_w scale/zp
  FakeValueInfo w_q{"w_q", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {4, 1, 1, 1}};
  w_q.initializer_value = &w_q_data;
  FakeValueInfo w_scale{"w_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  w_scale.initializer_value = &w_scale_data;
  FakeValueInfo w_zp{"w_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {}};
  w_zp.initializer_value = &w_zp_data;
  // DQ_w output (intermediate float)
  FakeValueInfo w_fp{"w_fp", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 1, 1, 1}};

  // Plain FP32 bias (no DQ wrapper): builder converts to SFIXED_POINT_32.
  FakeValueInfo bias{"bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4}};
  bias.initializer_value = &bias_data;

  // Conv output (intermediate float, NHWC)
  FakeValueInfo conv_out{"conv_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 8, 8, 4}};

  // Q_y scale/zp; graph output (NHWC)
  FakeValueInfo y_scale{"y_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  y_scale.initializer_value = &y_scale_data;
  FakeValueInfo y_zp{"y_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  y_zp.initializer_value = &y_zp_data;
  FakeValueInfo y_q{"y_q", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {1, 8, 8, 4}};

  // ---- Build 4-node QDQ graph: DQ_x, DQ_w, Conv(NHWC), Q_y ----
  graph_ = std::make_unique<FakeGraph>(FakeGraph{
      {{"dq_x", "DequantizeLinear", "", 13, {&x_q, &x_scale, &x_zp}, {&x_fp}, {}, 1},
       {"dq_w", "DequantizeLinear", "", 13, {&w_q, &w_scale, &w_zp}, {&w_fp}, {}, 2},
       {"conv", "Conv", "com.ms.internal.nhwc", 13, {&x_fp, &w_fp, &bias}, {&conv_out}, {}, 3},
       {"q_y", "QuantizeLinear", "", 13, {&conv_out, &y_scale, &y_zp}, {&y_q}, {}, 4}},
      {&x_q},
      {&y_q},
      {&x_scale, &x_zp, &w_q, &w_scale, &w_zp, &bias, &y_scale, &y_zp}});

  // Connect producers/consumers (must be set after graph_ is stable).
  x_fp.producer = &graph_->nodes[0];         // DQ_x → x_fp
  w_fp.producer = &graph_->nodes[1];         // DQ_w → w_fp
  conv_out.producer = &graph_->nodes[2];     // Conv → conv_out
  y_q.producer = &graph_->nodes[3];          // Q_y → y_q
  conv_out.consumers = {&graph_->nodes[3]};  // Q_y consumes conv_out (1 consumer → quantized output)

  // ---- Construct QDQ OrtNodeUnit ----
  QDQ::OrtNodeGroup qdq_group;
  qdq_group.target_node = graph_->nodes[2].AsNode();  // Conv
  qdq_group.dq_nodes = {graph_->nodes[0].AsNode(), graph_->nodes[1].AsNode()};
  qdq_group.q_nodes = {graph_->nodes[3].AsNode()};
  node_unit_ = std::make_unique<OrtNodeUnit>(graph_->AsGraph(), qdq_group, ctx_.stub_ort_api);

  // All 4 nodes map to the same QDQ unit (GetQnnNodeGroupsImpl requires every node to be mapped).
  node_unit_map_ = {{graph_->nodes[0].AsNode(), node_unit_.get()},
                    {graph_->nodes[1].AsNode(), node_unit_.get()},
                    {graph_->nodes[2].AsNode(), node_unit_.get()},
                    {graph_->nodes[3].AsNode(), node_unit_.get()}};

  inputs_.names = {"x_q"};
  inputs_.indices = {{"x_q", 0}};
  outputs_.names = {"y_q"};
  outputs_.indices = {{"y_q", 0}};

  wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_->AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                    *backend_->Get(), inputs_, outputs_, settings_);
  groups_.clear();
  Ort::Status get_groups_status = qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, 1, logger_);
  ASSERT_TRUE(get_groups_status.IsOK()) << get_groups_status.GetErrorMessage();
  ASSERT_EQ(groups_.size(), 1u);

  const Ort::Status status = groups_[0]->IsSupported(*wrapper_, logger_);

  // Gate must not produce a V68 float-rejection error.
  if (!status.IsOK()) {
    EXPECT_EQ(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos)
        << "V68 gate must not reject QDQ Conv with FP32 bias; got: " << status.GetErrorMessage();
  }

  // The builder must have quantized the FP32 bias to SFIXED_POINT_32.
  const auto& tensors = wrapper_->GetModelTensorsMap();
  ASSERT_NE(tensors.count("conv_bias_q"), 0u) << "Bias tensor 'conv_bias_q' not found in model";
  EXPECT_EQ(tensors.at("conv_bias_q").GetTensorDataType(), QNN_DATATYPE_SFIXED_POINT_32);
}

// QLinearConv carries multiple FP32 scale initializers (x_scale at index 1, w_scale at index 4,
// y_scale at index 7). All are at index > 0 with a quantized (UINT8) primary input, so none
// must trigger the V68 rejection.
//
// Each constant initializer requires a FakeOrtValue data backing so the op builder can read
// tensor data without dereferencing a null pointer when it reaches AddToModelBuilder.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, QLinearConv_Fp32ScaleInitializers_NotRejectedByV68Gate) {
  x_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  y_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  y_.shape = {1, 4, 6, 6};

  // Constant initializer data: scalar float scales, scalar uint8 zero-points, uint8 weight tensor.
  auto input_scale_data = FakeOrtValue::MakeFloat(0.1f);
  auto input_zp_data = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 128);
  auto weight_scale_data = FakeOrtValue::MakeFloat(0.1f);
  auto weight_zp_data = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 0);
  auto output_scale_data = FakeOrtValue::MakeFloat(0.1f);
  auto output_zp_data = FakeOrtValue::MakeInt(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 128);
  FakeOrtValue weight_data;
  weight_data.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  weight_data.shape = {4, 4, 3, 3};
  weight_data.uint8_values.assign(4 * 4 * 3 * 3, 1);

  FakeValueInfo x_scale{"x_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  x_scale.initializer_value = &input_scale_data;
  FakeValueInfo x_zp{"x_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  x_zp.initializer_value = &input_zp_data;
  FakeValueInfo w{"w", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {4, 4, 3, 3}};
  w.initializer_value = &weight_data;
  FakeValueInfo w_scale{"w_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  w_scale.initializer_value = &weight_scale_data;
  FakeValueInfo w_zp{"w_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  w_zp.initializer_value = &weight_zp_data;
  FakeValueInfo y_scale{"y_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {}};
  y_scale.initializer_value = &output_scale_data;
  FakeValueInfo y_zp{"y_zp", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {}};
  y_zp.initializer_value = &output_zp_data;

  const Ort::Status status = RunSingleNodeIsSupported(
      "QLinearConv", {&x_scale, &x_zp, &w, &w_scale, &w_zp, &y_scale, &y_zp}, QNN_HTP_DEVICE_ARCH_V68);
  if (!status.IsOK()) {
    EXPECT_EQ(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos)
        << "V68 gate must not reject QLinearConv with FP32 scale initializers; got: "
        << status.GetErrorMessage();
  }
}

// GRU with FP32 W/R initializers must be rejected on V68. GruBaseOpBuilder::ProcessInputs
// registers W and R as floating QNN tensors — they are not consumed/converted by the builder
// the way QLinearConv scales or Conv bias are. The blanket initializer exemption would have
// allowed this through; the explicit allowlist must reject it.
TEST_F(QnnUnit_NodeGroupV68FloatGateTest, Gru_Fp32WeightInitializers_RejectedByV68Gate) {
  x_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  y_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;

  FakeOrtValue w_data;
  w_data.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  w_data.shape = {1, 12, 4};
  w_data.float_values.assign(1 * 12 * 4, 0.0f);

  FakeOrtValue r_data;
  r_data.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  r_data.shape = {1, 12, 4};
  r_data.float_values.assign(1 * 12 * 4, 0.0f);

  FakeValueInfo w{"W", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 12, 4}};
  w.initializer_value = &w_data;
  FakeValueInfo r{"R", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 12, 4}};
  r.initializer_value = &r_data;

  ExpectRejectedByV68Gate(RunSingleNodeIsSupported("GRU", {&w, &r}, QNN_HTP_DEVICE_ARCH_V68));
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
