// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Component-tier tests for the HTP v68 FP32/FP16 rejection at GetCapability time. No live QNN library required.
//
//   QnnUnit_HtpV68BaseOpBuilderTest         - BaseOpBuilder::IsOpSupported rejects FP32/FP16 on v68 through
//                                             ProcessDataTypes and stays silent on v69.
//   QnnUnit_HtpV68Rank6ToRank5FusionTest    - TryQnnFusions rejects a fusion whose members carry FP32/FP16 tensors
//   QnnUnit_HtpV68HardSigmoidMulFusionTest    on v68, so the members fall back to individual node units. Non-float
//                                             fusions on v68 and float fusions on v69 are still accepted.
//
// The QnnNodeUnitWrapper::IsSupported gate for builders that bypass BaseOpBuilder (Conv, BatchNormalization) is
// covered by QnnUnit_NodeGroupV68FloatGateTest in qnn_node_group_test.cc.

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "HTP/QnnHtpDevice.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_node_group/utils.h"
#include "test/providers/qnn/infra/backend_contexts.h"
#include "test/providers/qnn/infra/mock_node_unit.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

namespace {

constexpr const char* kV68FloatRejection = "HTP v68";

std::unique_ptr<qnn::QnnModelWrapper> MakeV68HtpWrapper(OpBuilderTestContext& ctx) {
  ctx.backend_manager.HtpArch() = QNN_HTP_DEVICE_ARCH_V68;
  qnn::ModelSettings settings{};
  return ctx.CreateWrapper(settings, qnn::QnnBackendType::HTP);
}

Qnn_ErrorHandle_t StubValidateAlwaysOk(Qnn_BackendHandle_t, Qnn_OpConfig_t) {
  return QNN_BACKEND_NO_ERROR;
}

}  // namespace

// ---------------------------------------------------------------------------
// BaseOpBuilder::ProcessDataTypes backup check.
// ---------------------------------------------------------------------------

TEST(QnnUnit_HtpV68BaseOpBuilderTest, IsOpSupported_ReluFp32_Rejected) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeV68HtpWrapper(ctx);
  ASSERT_NE(wrapper, nullptr);

  auto input = MakeMockIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 4});
  auto output = MakeMockIODef("result", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 4});
  auto node_unit = MakeMockNodeUnit("Relu", {input}, {output});

  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Relu");
  ASSERT_NE(builder, nullptr);

  Ort::Status status = builder->IsOpSupported(*wrapper, node_unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "FP32 Relu must be rejected on HTP v68";
}

TEST(QnnUnit_HtpV68BaseOpBuilderTest, IsOpSupported_AddFp16_Rejected) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeV68HtpWrapper(ctx);
  ASSERT_NE(wrapper, nullptr);

  auto a = MakeMockIODef("a", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, std::vector<int64_t>{1, 4});
  auto b = MakeMockIODef("b", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, std::vector<int64_t>{1, 4});
  auto c = MakeMockIODef("c", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, std::vector<int64_t>{1, 4});
  auto node_unit = MakeMockNodeUnit("Add", {a, b}, {c});

  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Add");
  ASSERT_NE(builder, nullptr);

  Ort::Status status = builder->IsOpSupported(*wrapper, node_unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "FP16 Add must be rejected on HTP v68";
}

TEST(QnnUnit_HtpV68BaseOpBuilderTest, IsOpSupported_InverseFp32_Rejected) {
  OpBuilderTestContext ctx;
  auto wrapper = MakeV68HtpWrapper(ctx);
  ASSERT_NE(wrapper, nullptr);

  auto input = MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{2, 2});
  auto node_unit = MakeMockNodeUnit("Inverse", {input}, {output});

  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Inverse");
  ASSERT_NE(builder, nullptr);

  Ort::Status status = builder->IsOpSupported(*wrapper, node_unit, ctx.ort_logger);
  EXPECT_FALSE(status.IsOK()) << "FP32 Inverse must be rejected on HTP v68";
}

TEST(QnnUnit_HtpV68BaseOpBuilderTest, IsOpSupported_ReluFp32OnV69_NotRejected) {
  OpBuilderTestContext ctx;
  ctx.backend_manager.HtpArch() = QNN_HTP_DEVICE_ARCH_V69;
  ctx.qnn_interface.backendValidateOpConfig = StubValidateAlwaysOk;
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings, qnn::QnnBackendType::HTP);
  ASSERT_NE(wrapper, nullptr);

  auto input = MakeMockIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 4});
  auto output = MakeMockIODef("result", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{1, 4});
  auto node_unit = MakeMockNodeUnit("Relu", {input}, {output});

  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Relu");
  ASSERT_NE(builder, nullptr);

  Ort::Status status = builder->IsOpSupported(*wrapper, node_unit, ctx.ort_logger);
  if (!status.IsOK()) {
    EXPECT_EQ(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos)
        << "v68 guard must not fire on V69; got: " << status.GetErrorMessage();
  }
}

// Initializer exemption: FP32 scalar min and max are constant initializers at indices 1 and 2.
// When the primary (data) input is quantized (UINT8), ProcessDataTypes must exempt them and
// not raise the V68 float rejection.
TEST(QnnUnit_HtpV68BaseOpBuilderTest, IsOpSupported_ClipUint8_Fp32MinMaxInitializers_NotRejected) {
  g_mock_init_reg.clear();
  g_mock_init_reg.AddScalarFloat("min", -1.0f);
  g_mock_init_reg.AddScalarFloat("max", 1.0f);

  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  // Prevent null-ptr crash in backendValidateOpConfig: the rejection tests bail out in
  // ProcessDataTypes before the backend is touched, but this "not rejected" test passes
  // through to AddToModelBuilder(do_op_validation=true) which calls backendValidateOpConfig.
  ctx.qnn_interface.backendValidateOpConfig = StubValidateAlwaysOk;
  auto wrapper = MakeV68HtpWrapper(ctx);
  ASSERT_NE(wrapper, nullptr);

  auto data = MakeMockIODef("data", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{1, 4});
  auto min = MakeMockIODef("min", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{});
  auto max = MakeMockIODef("max", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{});
  auto output = MakeMockIODef("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, std::vector<int64_t>{1, 4});
  auto node_unit = MakeMockNodeUnit("Clip", {data, min, max}, {output});

  const qnn::IOpBuilder* builder = qnn::GetOpBuilder("Clip");
  ASSERT_NE(builder, nullptr);

  Ort::Status status = builder->IsOpSupported(*wrapper, node_unit, ctx.ort_logger);
  if (!status.IsOK()) {
    EXPECT_EQ(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos)
        << "V68 guard must not reject quantized Clip with FP32 min/max initializers; got: "
        << status.GetErrorMessage();
  }
}

// ---------------------------------------------------------------------------
// TryQnnFusions v68 float check.
//
// Fusions bypass QnnNodeUnitWrapper::IsSupported, so TryQnnFusions applies the v68 float check to every fusion
// member. Each fixture builds a graph that exactly one fusion matches and whose backend validation is stubbed to
// succeed, so the v68 check is the only thing that can reject the fusion. Every graph reads from "x" and writes "y".
// ---------------------------------------------------------------------------

namespace {

constexpr std::array<int64_t, 6> kTransposePerm{0, 1, 2, 4, 3, 5};
constexpr float kHardSwishAlpha = 1.0f / 6.0f;
constexpr float kHardSwishBeta = 0.5f;

int fusion_validate_calls = 0;

Qnn_ErrorHandle_t CountFusionValidateCalls(Qnn_BackendHandle_t, Qnn_OpConfig_t) {
  ++fusion_validate_calls;
  return QNN_SUCCESS;
}

// Copies a fixed-size attribute payload with the probe-then-read contract of ReadOpAttr.
OrtStatus* CopyAttrPayload(const void* data, size_t size, void* buffer, size_t buffer_size, size_t* out_size) {
  *out_size = size;
  if (buffer != nullptr) {
    if (buffer_size < size) {
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Attribute buffer is too small");
    }
    std::memcpy(buffer, data, size);
  }
  return nullptr;
}

class HtpV68FusionTestBase : public ::testing::Test {
 protected:
  void SetUp() override {
    InstallFakeGraphApiStubs(ctx_.stub_ort_api);
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeValueInfo*>(vi)->name;
      *out = name == "shape1" || name == "shape2";
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    // FakeOpAttr carries no float payload, so the attributes used by these graphs are served by name: the rank-6
    // transpose permutation and the HardSwish HardSigmoid coefficients.
    ctx_.stub_ort_api.ReadOpAttr = [](const OrtOpAttr* attr, OrtOpAttrType type, void* buffer,
                                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeOpAttr*>(attr)->name;
      if (type == OrtOpAttrType::ORT_OP_ATTR_INTS && name == "perm") {
        return CopyAttrPayload(kTransposePerm.data(), sizeof(kTransposePerm), buffer, buffer_size, out_size);
      }
      if (type == OrtOpAttrType::ORT_OP_ATTR_FLOAT && (name == "alpha" || name == "beta")) {
        const float value = name == "alpha" ? kHardSwishAlpha : kHardSwishBeta;
        return CopyAttrPayload(&value, sizeof(value), buffer, buffer_size, out_size);
      }
      *out_size = 0;
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Unexpected attribute read");
    };
    api_guard_ = std::make_unique<OrtGlobalApiOverride>(&ctx_.stub_ort_api);
    backend_ = std::make_unique<StubBackendManager>(ctx_.MakeApiPtrs(), logger_);
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = CountFusionValidateCalls;
    fusion_validate_calls = 0;

    inputs_.names = {"x"};
    inputs_.indices = {{"x", 0}};
    outputs_.names = {"y"};
    outputs_.indices = {{"y", 0}};
  }

  // Sets the activation element type and HTP arch, then groups the graph through GetQnnNodeGroups.
  void GroupGraph(const FakeGraph& graph, const std::vector<FakeValueInfo*>& activations,
                  ONNXTensorElementDataType elem_type, QnnHtpDevice_Arch_t htp_arch) {
    for (FakeValueInfo* vi : activations) {
      vi->elem_type = elem_type;
    }
    backend_->HtpArch() = htp_arch;

    for (const auto& node : graph.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    const Ort::Status status = qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }

  void ExpectFused(const char* fusion_type) {
    ASSERT_EQ(groups_.size(), 1u);
    EXPECT_EQ(groups_[0]->Type(), fusion_type);
    EXPECT_EQ(groups_[0]->GetNodeUnits().size(), node_units_.size());
  }

  // `fusion_validate_count` is the number of backend validations the fusion performs; seeing all of them proves
  // the fusion matched and passed validation, so only the v68 check could have rejected it.
  void ExpectRejectedFusionFallsBack(int fusion_validate_count) {
    EXPECT_EQ(fusion_validate_calls, fusion_validate_count);

    // Each member falls back to its own node unit, and the rejected fusion's validation tensors are rolled back.
    ASSERT_EQ(groups_.size(), node_units_.size());
    for (size_t i = 0; i < groups_.size(); ++i) {
      EXPECT_EQ(groups_[i]->Type(), "OrtNodeUnit");
      EXPECT_EQ(groups_[i]->GetTargetNodeUnit(), node_units_[i].get());
    }
    EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());

    // The fallback node units hit the same gate in QnnNodeUnitWrapper::IsSupported before reaching an op builder.
    for (const auto& group : groups_) {
      const Ort::Status status = group->IsSupported(*wrapper_, logger_);
      ASSERT_FALSE(status.IsOK()) << group->GetTargetNodeUnit()->Name();
      EXPECT_NE(status.GetErrorMessage().find(kV68FloatRejection), std::string::npos) << status.GetErrorMessage();
    }
    EXPECT_EQ(fusion_validate_calls, fusion_validate_count)
        << "An op builder ran; the v68 gate must reject before dispatch.";
  }

  // These dependencies outlive the graph and model objects below.
  OrtApiStubContext ctx_;
  std::unique_ptr<OrtGlobalApiOverride> api_guard_;
  Ort::Logger logger_{MakeNullLogger()};
  std::unique_ptr<StubBackendManager> backend_;

  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

// Rank6ToRank5Fusion has no dtype constraint of its own, so it also covers the non-float case:
//
//   x[2,3,4,5,6] -> Reshape(shape1) -> r1[1,2,3,4,5,6] -> Transpose(perm) -> t[1,2,3,5,4,6]
//                -> Reshape(shape2) -> y[2,3,5,4,6]
class QnnUnit_HtpV68Rank6ToRank5FusionTest : public HtpV68FusionTestBase {
 protected:
  void SetUp() override {
    HtpV68FusionTestBase::SetUp();
    perm_attr_.name = "perm";
    perm_attr_.type = OrtOpAttrType::ORT_OP_ATTR_INTS;
    x_.consumers = {&graph_.nodes[0]};
    r1_.producer = &graph_.nodes[0];
    r1_.consumers = {&graph_.nodes[1]};
    t_.producer = &graph_.nodes[1];
    t_.consumers = {&graph_.nodes[2]};
    y_.producer = &graph_.nodes[2];
  }

  void Group(ONNXTensorElementDataType elem_type, QnnHtpDevice_Arch_t htp_arch) {
    GroupGraph(graph_, {&x_, &r1_, &t_, &y_}, elem_type, htp_arch);
  }

  void ExpectFused() {
    HtpV68FusionTestBase::ExpectFused("Rank6ToRank5Fusion");
    // The committed validation registers the reduced rank-5 intermediate.
    ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("r1"));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), (std::vector<uint32_t>{2, 3, 4, 5, 6}));
  }

  // Reshape, Transpose, Reshape.
  static constexpr int kValidateCount = 3;

  // The shapes deliberately avoid SpaceToDepth and ChannelShuffle so Rank6ToRank5Fusion is the matching candidate.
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
};

TEST_F(QnnUnit_HtpV68Rank6ToRank5FusionTest, GetQnnNodeGroups_Fp32OnV68_FallsBackToNodeUnits) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_HTP_DEVICE_ARCH_V68));
  ExpectRejectedFusionFallsBack(kValidateCount);
}

TEST_F(QnnUnit_HtpV68Rank6ToRank5FusionTest, GetQnnNodeGroups_Fp16OnV68_FallsBackToNodeUnits) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, QNN_HTP_DEVICE_ARCH_V68));
  ExpectRejectedFusionFallsBack(kValidateCount);
}

// Fusions are not rejected wholesale on v68: a fusion with no float members is still accepted.
TEST_F(QnnUnit_HtpV68Rank6ToRank5FusionTest, GetQnnNodeGroups_Int32OnV68_Fused) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, QNN_HTP_DEVICE_ARCH_V68));
  ExpectFused();
}

// The check is specific to v68; the same float fusion is accepted on v69.
TEST_F(QnnUnit_HtpV68Rank6ToRank5FusionTest, GetQnnNodeGroups_Fp32OnV69_Fused) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_HTP_DEVICE_ARCH_V69));
  ExpectFused();
}

// HardSigmoidMulFusion folds a HardSwish into a single ElementWiseNeuron. Unlike Rank6ToRank5Fusion it only
// validates once and its intermediate never reaches the model, so this covers a float-only fusion whose rejected
// members leave no registered tensors behind:
//
//   x[1,4] -> HardSigmoid(alpha=1/6, beta=0.5) -> hs[1,4] -> Mul(x, hs) -> y[1,4]
class QnnUnit_HtpV68HardSigmoidMulFusionTest : public HtpV68FusionTestBase {
 protected:
  void SetUp() override {
    HtpV68FusionTestBase::SetUp();
    alpha_attr_.name = "alpha";
    alpha_attr_.type = OrtOpAttrType::ORT_OP_ATTR_FLOAT;
    beta_attr_.name = "beta";
    beta_attr_.type = OrtOpAttrType::ORT_OP_ATTR_FLOAT;
    x_.consumers = {&graph_.nodes[0], &graph_.nodes[1]};
    hs_.producer = &graph_.nodes[0];
    hs_.consumers = {&graph_.nodes[1]};
    y_.producer = &graph_.nodes[1];
  }

  void Group(ONNXTensorElementDataType elem_type, QnnHtpDevice_Arch_t htp_arch) {
    GroupGraph(graph_, {&x_, &hs_, &y_}, elem_type, htp_arch);
  }

  // The single ElementWiseNeuron(HardSwish).
  static constexpr int kValidateCount = 1;

  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeValueInfo hs_{"hs", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 4}};
  FakeOpAttr alpha_attr_;
  FakeOpAttr beta_attr_;
  FakeGraph graph_{{
                       {"hardsigmoid", "HardSigmoid", "", 13, {&x_}, {&hs_}, {{"alpha", &alpha_attr_}, {"beta", &beta_attr_}}, 0},
                       {"mul", "Mul", "", 13, {&x_, &hs_}, {&y_}, {}, 1},
                   },
                   {&x_},
                   {&y_},
                   {}};
};

TEST_F(QnnUnit_HtpV68HardSigmoidMulFusionTest, GetQnnNodeGroups_Fp32OnV68_FallsBackToNodeUnits) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_HTP_DEVICE_ARCH_V68));
  ExpectRejectedFusionFallsBack(kValidateCount);
}

TEST_F(QnnUnit_HtpV68HardSigmoidMulFusionTest, GetQnnNodeGroups_Fp16OnV68_FallsBackToNodeUnits) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, QNN_HTP_DEVICE_ARCH_V68));
  ExpectRejectedFusionFallsBack(kValidateCount);
}

TEST_F(QnnUnit_HtpV68HardSigmoidMulFusionTest, GetQnnNodeGroups_Fp32OnV69_Fused) {
  ASSERT_NO_FATAL_FAILURE(Group(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_HTP_DEVICE_ARCH_V69));
  ExpectFused("HardSigmoidMulFusion");
}

}  // namespace

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
