// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__linux__) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))

#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reciprocal/reciprocal_utils.h"

namespace onnxruntime {
namespace test {
namespace {

void RunReciprocalFloatingSnapshot(const ReciprocalSpec& spec) {
  const auto options = MakeReciprocalProviderOptions(spec);
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  const std::string mode = spec.mode;
  ASSERT_TRUE(mode == "float32" || mode == "float16");
  ASSERT_EQ(spec.inputs.size(), 1u);
  const auto dtype = mode == "float32" ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                                       : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

  g_mock_init_reg.clear();
  OpBuilderTestContext ctx;
  SetupMockInitRegistryStubs(ctx);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"input_defs_1_0"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto input = MakeMockIODef("input_defs_1_0", dtype, spec.inputs[0].shape);
  const auto output = MakeMockIODef("Y", dtype, spec.output_shape);
  auto node = MakeMockNodeUnit("Reciprocal", {input}, {output}, "Reciprocal_node", "", spec.opset);
  const auto* builder = qnn::GetOpBuilder("Reciprocal");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertReciprocalGraph(wrapper->GetQnnJSONGraph(), spec));

  // JSON protects the static numerator metadata and its Divide connection;
  // inspect the actual buffer as well to protect its scalar-one value.
  size_t numerator_count = 0;
  for (const auto& [name, tensor_wrapper] : wrapper->GetModelTensorsMap()) {
    const auto& tensor = tensor_wrapper.GetQnnTensor();
    if (qnn::GetQnnTensorType(tensor) != QNN_TENSOR_TYPE_STATIC) continue;
    ++numerator_count;
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    ASSERT_NE(buffer.data, nullptr);
    if (mode == "float32") {
      ASSERT_EQ(buffer.dataSize, sizeof(float));
      float value = 0;
      std::memcpy(&value, buffer.data, sizeof(value));
      EXPECT_FLOAT_EQ(value, 1.0f);
    } else {
      ASSERT_EQ(buffer.dataSize, sizeof(uint16_t));
      uint16_t bits = 0;
      std::memcpy(&bits, buffer.data, sizeof(bits));
      EXPECT_EQ(bits, Ort::Float16_t(1.0f).val);
    }
  }
  ASSERT_EQ(numerator_count, 1u);
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "", __FILE__);
}

}  // namespace

class QnnSnapshot_Reciprocal_OpBuilderTest : public QnnHTPBackendTests,
                                             public ::testing::WithParamInterface<ReciprocalSpec> {};

TEST_P(QnnSnapshot_Reciprocal_OpBuilderTest, Case) {
  RunReciprocalFloatingSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Reciprocal_OpBuilderTest, ::testing::Values(kReciprocalSpecs[0], kReciprocalSpecs[1]),
    [](const ::testing::TestParamInfo<ReciprocalSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
