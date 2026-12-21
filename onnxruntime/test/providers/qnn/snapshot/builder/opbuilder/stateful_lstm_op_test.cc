// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/snapshot/snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/stateful_lstm/statefullstm_utils.h"

namespace onnxruntime::test {
namespace {

MockNodeUnit MakeStatefulLstmSnapshotNode(const StatefulLstmSpec& spec) {
  g_mock_init_reg.clear();
  std::vector<OrtNodeUnitIODef> inputs;
  for (size_t i = 0; i < 8; ++i) {
    inputs.push_back(spec.input_shapes[i].empty()
                         ? MakeMockIODef("", ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED)
                         : MakeMockIODef(kStatefulLstmInputNames[i], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.input_shapes[i]));
  }
  inputs.push_back(MakeMockIODef("slstm_reset", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, std::vector<int64_t>{}));
  std::vector<OrtNodeUnitIODef> outputs;
  for (size_t i = 0; i < 3; ++i)
    outputs.push_back(MakeMockIODef(kStatefulLstmOutputNames[i], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, spec.output_shapes[i]));
  return MakeMockNodeUnit("StatefulLstm", std::move(inputs), std::move(outputs), spec.node_name, "qti_aisw", 1, 0,
                          {FakeOpAttr::MakeString("direction", spec.direction), FakeOpAttr::MakeInt64("hidden_size", 4)});
}

void RunStatefulLstmSnapshot(const StatefulLstmSpec& spec) {
  QnnRealHtpBackendManagerContext htp;
  if (!htp.IsValid()) {
    GTEST_SKIP() << "QNN HTP library/context unavailable";
  }
  OpBuilderTestContext ctx;
  auto node = MakeStatefulLstmSnapshotNode(spec);
  SetupMockInitRegistryStubs(ctx);
  auto wrapper = MakeSnapshotWrapperHtpJson(ctx, htp, {"X", "W", "R", "slstm_reset"}, {"Y", "Y_h", "Y_c"});
  ASSERT_NE(wrapper, nullptr);
  const auto* builder = qnn::GetOpBuilder("StatefulLstm");
  ASSERT_NE(builder, nullptr);
  ASSERT_TRUE(builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false).IsOK());
  ASSERT_TRUE(wrapper->ComposeQnnGraph(true));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmGraph(wrapper->GetQnnJSONGraph(), spec));
  ASSERT_NO_FATAL_FAILURE(AssertStatefulLstmStaticZeros(*wrapper));
  if (::testing::Test::HasFailure()) return;
  AssertSnapshotJson(*wrapper, spec.name, "snapshot/builder/opbuilder/stateful_lstm");
}

}  // namespace

class QnnSnapshot_StatefulLstm_OpBuilderTest : public ::testing::Test {};

TEST_F(QnnSnapshot_StatefulLstm_OpBuilderTest, StatefulLSTM_Fp16_matches_standard_lstm_across_inferences) {
  RunStatefulLstmSnapshot(kStatefulLstmSpecs[13]);
}

}  // namespace onnxruntime::test

#endif
