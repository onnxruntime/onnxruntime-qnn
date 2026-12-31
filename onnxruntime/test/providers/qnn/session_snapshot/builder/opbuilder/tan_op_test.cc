// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "test/providers/qnn/infra/snapshot_golden_utils.h"
#define QNN_TAN_G06_SESSION_HELPERS
#include "test/providers/qnn/test_support/builder/opbuilder/tan/tan_utils.h"
#undef QNN_TAN_G06_SESSION_HELPERS

namespace onnxruntime::test {
namespace {

template <typename QuantType>
void RunTanQDQSessionSnapshot(const char* golden) {
  const auto input = MakeTanInput(true);
  std::unique_ptr<ModelAndBuilder> reference;
  CreateModelInMemory(reference, BuildTanFp32Model(input), kTanQDQOpset);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(reference->model_data, "tan_snapshot_reference", reference->builder.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  std::vector<QuantParams<QuantType>> output_params{
      GetDataQuantParams<QuantType>({outputs[0].GetTensorData<float>(), info.GetElementCount()})};
  QuantParams<QuantType> observed_output{};
  const auto build_qdq = BuildTanQDQModel(input, observed_output);
  std::unique_ptr<ModelAndBuilder> model;
  CreateModelInMemory(model, [&](ModelTestBuilder& builder) { build_qdq(builder, output_params); }, kTanQDQOpset);

  QnnScopedTempDir dump;
  ProviderOptions options{{"backend_type", "htp"},
                          {"offload_graph_io_quantization", "0"},
                          {"dump_json_qnn_graph", "1"},
                          {"json_qnn_graph_dir", dump.path().string()}};
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  ASSERT_NO_FATAL_FAILURE(VerifyQnnEpModelAssignment(model->model_data, golden, options, ExpectedEPNodeAssignment::All));
  nlohmann::json graph;
  ASSERT_NO_FATAL_FAILURE(ReadTanGraph(dump.path(), graph));
  ASSERT_NO_FATAL_FAILURE(AssertTanGraph(graph, false, MakeTanBoundaryEncoding(GetTestInputQuantParams<QuantType>(input)),
                                         MakeTanBoundaryEncoding(observed_output)));
  NormalizeQnnJSONGraph(graph);
  CompareOrWriteGolden(graph.dump(2) + "\n", golden, DeriveGoldenSubdirFromFile(__FILE__), "Session-snapshot");
}

}  // namespace

class QnnSnapshot_Tan_SessionTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_Tan_SessionTest, QDQU8) {
  RunTanQDQSessionSnapshot<uint8_t>("QDQU8");
}

TEST_F(QnnSnapshot_Tan_SessionTest, QDQU16) {
  RunTanQDQSessionSnapshot<uint16_t>("QDQU16");
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
