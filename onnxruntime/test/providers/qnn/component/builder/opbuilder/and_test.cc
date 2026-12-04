// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/and_graph_assertions.h"
#include "test/providers/qnn/infra/and_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"

namespace onnxruntime {
namespace test {
namespace {

// Capture the actual config at the backend boundary, rather than inferring node
// emission from tensor existence. This stub checks metadata, not SDK support.
qnn::utils::QnnJSONGraph g_validated_graph;
size_t g_validation_calls = 0;

Qnn_ErrorHandle_t CaptureAndValidation(Qnn_BackendHandle_t, Qnn_OpConfig_t config) {
  ++g_validation_calls;
  EXPECT_EQ(config.version, QNN_OPCONFIG_VERSION_1);
  if (config.version != QNN_OPCONFIG_VERSION_1) return QNN_COMMON_ERROR_GENERAL;
  EXPECT_EQ(config.v1.numOfInputs, 2u);
  EXPECT_EQ(config.v1.numOfOutputs, 1u);
  EXPECT_EQ(config.v1.numOfParams, 0u);
  if (config.v1.numOfInputs != 2 || config.v1.numOfOutputs != 1 ||
      config.v1.numOfParams != 0 || !config.v1.inputTensors || !config.v1.outputTensors) {
    return QNN_COMMON_ERROR_GENERAL;
  }
  qnn::QnnOpConfigWrapper copied(
      config.v1.name, config.v1.packageName, config.v1.typeName,
      std::vector<Qnn_Tensor_t>(config.v1.inputTensors, config.v1.inputTensors + config.v1.numOfInputs),
      std::vector<Qnn_Tensor_t>(config.v1.outputTensors, config.v1.outputTensors + config.v1.numOfOutputs), {});
  g_validated_graph.AddOp(copied);
  return QNN_SUCCESS;
}

}  // namespace

class QnnUnit_And_ComponentTest : public ::testing::TestWithParam<AndSpec> {};

TEST_P(QnnUnit_And_ComponentTest, ValidatesBoolTensorContract) {
  const AndSpec& spec = GetParam();
  const auto* builder = qnn::GetOpBuilder("And");
  ASSERT_NE(builder, nullptr);
  OpBuilderTestContext ctx;
  RegisterAndInitializers(spec, ctx);
  g_validation_calls = 0;
  g_validated_graph = qnn::utils::QnnJSONGraph();
  ctx.qnn_interface.backendValidateOpConfig = CaptureAndValidation;
  auto wrapper = MakeSnapshotWrapper(ctx, AndGraphInputNames(spec), {"Y"});
  auto node = MakeAndNodeUnit(spec);
  auto status = builder->IsOpSupported(*wrapper, node, ctx.ort_logger);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_EQ(g_validation_calls, 1u);
  ASSERT_NO_FATAL_FAILURE(AssertAndTensors(*wrapper, spec));
  AssertAndGraph(g_validated_graph.Finalize().at("graph"), *wrapper);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnUnit_And_ComponentTest, ::testing::ValuesIn(kAndSpecs),
    [](const ::testing::TestParamInfo<AndSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
