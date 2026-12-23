// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Session-level snapshot tests for the AveragePool family.

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/pool/pool_utils.h"

namespace onnxruntime {
namespace test {
namespace {

GetTestModelFn BuildAveragePoolQDQSessionModel(const AveragePoolSpec& spec,
                                               std::optional<PoolQuantization>& output) {
  auto build_f32 = BuildAveragePoolFp32Model(spec);
  auto build_qdq = BuildAveragePoolQDQModel(spec, output);
  return [build_f32, build_qdq](ModelTestBuilder& builder) {
    // Match TestQDQModelAccuracy: derive output QDQ from the CPU float reference.
    ModelTestBuilder f32_builder;
    build_f32(f32_builder);
    for (const auto& [domain, version] :
         std::unordered_map<std::string, int>{{"", 18}, {kMSDomain, 1}}) {
      auto* opset = f32_builder.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    f32_builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string model_data;
    ASSERT_TRUE(f32_builder.model_.SerializeToString(&model_data));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model_data, "averagepool_snapshot_f32", f32_builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const gsl::span<const float> values(outputs[0].GetTensorData<float>(), info.GetElementCount());
    std::vector<QuantParams<uint8_t>> output_qparams{GetDataQuantParams<uint8_t>(values)};
    build_qdq(builder, output_qparams);
  };
}

void RunAveragePoolSessionSnapshot(const AveragePoolSpec& spec) {
  const auto options = MakePoolProviderOptions();
  const auto expected = MakePoolGraphContract(spec);
  if (spec.data_type == AveragePoolDataType::Float) {
    // The rank-3 FP32 reshape-fusion path is not supported on HTP V68.
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
    AssertSessionSnapshotJson(BuildAveragePoolFp32Model(spec), options, 18, spec.name, "",
                              [&](const auto& graph) { AssertPoolGraph(graph, expected); });
    return;
  }

  const auto input = MakePoolQuantization(GetTestInputQuantParams<uint8_t>(MakeAveragePoolInput(spec)));
  std::optional<PoolQuantization> output;
  AssertSessionSnapshotJson(BuildAveragePoolQDQSessionModel(spec, output), options, 18, spec.name, "",
                            [&](const auto& graph) {
                              ASSERT_TRUE(output.has_value());
                              AssertPoolGraph(graph, expected, input, output);
                            });
}

}  // namespace

class QnnSnapshot_AveragePool_SessionTest : public ::testing::TestWithParam<AveragePoolSpec> {};

TEST_P(QnnSnapshot_AveragePool_SessionTest, Case) {
  RunAveragePoolSessionSnapshot(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_AveragePool_SessionTest,
    ::testing::ValuesIn(kAveragePoolSpecs),
    [](const ::testing::TestParamInfo<AveragePoolSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
