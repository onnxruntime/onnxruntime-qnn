// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstddef>
#include <cstring>

#include "gsl/util"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/groupnormalization/groupnormalization_utils.h"

namespace onnxruntime::test {
namespace {

struct GroupNormalizationEpsilonAttribute {
  decltype(OrtApi::OpAttr_GetType) get_type;
  decltype(OrtApi::ReadOpAttr) read;
  const OrtOpAttr* attr;
  float value;
};

thread_local const GroupNormalizationEpsilonAttribute* groupnormalization_epsilon_attribute = nullptr;

void InstallGroupNormalizationEpsilonStubs(OrtApi& api, const GroupNormalizationEpsilonAttribute& epsilon) {
  groupnormalization_epsilon_attribute = &epsilon;
  api.OpAttr_GetType = [](const OrtOpAttr* attr, OrtOpAttrType* type) noexcept -> OrtStatus* {
    const auto& state = *groupnormalization_epsilon_attribute;
    if (attr != state.attr) return state.get_type(attr, type);
    *type = ORT_OP_ATTR_FLOAT;
    return nullptr;
  };
  api.ReadOpAttr = [](const OrtOpAttr* attr, OrtOpAttrType type, void* buffer,
                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
    const auto& state = *groupnormalization_epsilon_attribute;
    if (attr != state.attr || type != ORT_OP_ATTR_FLOAT) return state.read(attr, type, buffer, buffer_size, out_size);
    *out_size = sizeof(state.value);
    if (buffer != nullptr && buffer_size >= *out_size) {
      std::memcpy(buffer, &state.value, *out_size);
    }
    return nullptr;
  };
}

void RunGroupNormalizationFp32Snapshot(const GroupNormalizationFloatSpec& spec) {
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend unavailable";

  g_mock_init_reg.clear();
  const auto clear_initializers = gsl::finally([] { g_mock_init_reg.clear(); });
  const std::vector<int64_t> affine_shape{spec.shape[1]};
  g_mock_init_reg.AddTensorFloat("scale", affine_shape, spec.scale);
  g_mock_init_reg.AddTensorFloat("bias", affine_shape, spec.bias);
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"X"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);

  const auto nhwc = MakeGroupNormalizationChannelLastShape(spec.shape);
  const auto input = MakeMockIODef("X", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, nhwc);
  const auto scale = MakeMockIODef("scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, affine_shape);
  const auto bias = MakeMockIODef("bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, affine_shape);
  const auto output = MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, nhwc);
  auto node = MakeMockNodeUnit("GroupNormalization", {input, scale, bias}, {output}, "group_norm",
                               kMSInternalNHWCDomain, kGroupNormalizationOpset, 0,
                               {FakeOpAttr::MakeInt64("num_groups", spec.groups),
                                FakeOpAttr::MakeInt64("epsilon", 0)});

  const auto* builder = qnn::GetOpBuilder("GroupNormalization");
  ASSERT_NE(builder, nullptr);
  {
    // The shared mock has no scalar FLOAT payload support. Adapt only this
    // model's epsilon read; all other accesses go to the maintained mock.
    OrtApi api = Ort::GetApi();
    const OrtOpAttr* epsilon_attr = nullptr;
    ASSERT_EQ(api.Node_GetAttributeByName(&node.Get().GetNode(), "epsilon", &epsilon_attr), nullptr);
    ASSERT_NE(epsilon_attr, nullptr);
    const GroupNormalizationEpsilonAttribute epsilon{api.OpAttr_GetType, api.ReadOpAttr, epsilon_attr, spec.epsilon};
    const auto restore_epsilon = gsl::finally([] { groupnormalization_epsilon_attribute = nullptr; });
    InstallGroupNormalizationEpsilonStubs(api, epsilon);
    OrtGlobalApiOverride override(&api);
    const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }

  ASSERT_TRUE(wrapper->ComposeQnnGraph(/*build_json_qnn_graph=*/true));
  const auto& graph = wrapper->GetQnnJSONGraph().at("graph");
  const nlohmann::json* norm = nullptr;
  ASSERT_NO_FATAL_FAILURE(AssertGroupNormalizationGraph(graph, spec.shape, spec.groups, spec.epsilon, false, norm));
  EXPECT_EQ(graph.at("nodes").size(), 1u);
  EXPECT_EQ(norm->at("input_names"), nlohmann::json::array({"X", "scale", "bias"}));
  EXPECT_EQ(norm->at("output_names"), nlohmann::json::array({"Y"}));
  AssertGroupNormalizationFp32Boundaries(graph, nhwc, "X", "Y");
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/groupnormalization");
}

}  // namespace

TEST(QnnSnapshot_GroupNormalization_OpBuilderTest, GroupNorm_Float_Default) {
  RunGroupNormalizationFp32Snapshot(kGroupNormalizationFloatDefault);
}

TEST(QnnSnapshot_GroupNormalization_OpBuilderTest, GroupNorm_Float_MultipleGroups) {
  RunGroupNormalizationFp32Snapshot(kGroupNormalizationFloatMultipleGroups);
}

TEST(QnnSnapshot_GroupNormalization_OpBuilderTest, GroupNorm_Float_LargeEpsilon) {
  RunGroupNormalizationFp32Snapshot(kGroupNormalizationFloatLargeEpsilon);
}

TEST(QnnSnapshot_GroupNormalization_OpBuilderTest, GroupNorm_Float_3D) {
  RunGroupNormalizationFp32Snapshot(kGroupNormalizationFloat3D);
}

}  // namespace onnxruntime::test

#endif
