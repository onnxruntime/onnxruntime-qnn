// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_specs.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stft/stft_utils.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_Stft_OpBuilderTest : public ::testing::TestWithParam<StftSpec> {};

TEST_P(QnnSnapshot_Stft_OpBuilderTest, Case) {
  const auto& spec = GetParam();
  g_mock_init_reg.clear();
  if (spec.scalar_int64) {
    g_mock_init_reg.AddScalarInt64("frame_step", 8);
    if (spec.has_length) g_mock_init_reg.AddScalarInt64("frame_length", 16);
  } else {
    g_mock_init_reg.AddScalarInt32("frame_step", 8);
    if (spec.has_length) g_mock_init_reg.AddScalarInt32("frame_length", 16);
  }
  if (spec.has_window) {
    MockInitSpec window;
    window.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    window.dims = {16};
    const std::vector<float> data(16, 1.0f);
    window.raw_bytes.resize(data.size() * sizeof(float));
    std::memcpy(window.raw_bytes.data(), data.data(), window.raw_bytes.size());
    g_mock_init_reg.Add("window", std::move(window));
  }
  OpBuilderTestContext context;
  SetupMockInitRegistryStubs(context);
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) GTEST_SKIP() << "QNN HTP backend not available";
  auto wrapper = MakeSnapshotWrapperHtpJson(context, htp, {"signal"}, {"Y"});
  ASSERT_NE(wrapper, nullptr);
  const auto scalar_type = spec.scalar_int64 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  std::vector<OrtNodeUnitIODef> inputs{
      MakeMockIODef("signal", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.MakeStftInputShape()),
      MakeMockIODef("frame_step", scalar_type, std::vector<int64_t>{})};
  if (spec.has_window) {
    inputs.push_back(MakeMockIODef("window", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{16}));
  } else if (spec.has_length) {
    inputs.push_back(MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED));
  }
  if (spec.has_length) inputs.push_back(MakeMockIODef("frame_length", scalar_type, std::vector<int64_t>{}));
  std::vector<FakeOpAttr> attrs;
  if (spec.onesided) attrs.push_back(FakeOpAttr::MakeInt64("onesided", *spec.onesided));
  auto node = MakeMockNodeUnit("STFT", inputs,
                               {MakeMockIODef("Y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.MakeStftOutputShape())},
                               "STFT", "", 17, 0, attrs);
  if (!spec.has_window && spec.has_length) {
    // The legal ONNX absent-window slot must reach the real NodeUnit path.
    ASSERT_EQ(node.Get().Inputs().size(), 4u);
    EXPECT_TRUE(node.Get().Inputs()[2].name.empty());
    EXPECT_EQ(node.Get().Inputs()[2].type, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED);
    EXPECT_EQ(node.Get().Inputs()[3].name, "frame_length");
  }
  const auto* builder = qnn::GetOpBuilder("STFT");
  ASSERT_NE(builder, nullptr);
  const auto status = builder->AddToModelBuilder(*wrapper, node, context.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertStftGraph(wrapper->GetQnnJSONGraph(), spec));
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/stft");
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Stft_OpBuilderTest, ::testing::ValuesIn(MakeStftGraphSpecs()),
    [](const ::testing::TestParamInfo<StftSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
