// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include <unordered_map>

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Snapshot metadata must use the actual CPU float outputs, just as
// TestQDQModelAccuracy does. An analytic mean or fixed scale would change parity.
template <typename QType>
void ComputeReduceMeanOutputQuantParams(const ReduceMeanSpec& spec,
                                        std::vector<QuantParams<QType>>& output_qparams) {
  ModelTestBuilder helper;
  BuildReduceMeanFloatModel(helper, spec);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain);
    import->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string serialized;
  helper.model_.SerializeToString(&serialized);
  std::vector<Ort::Value> outputs;
  InferenceModelCPU(serialized, "f32_model_logger", helper.feeds_, outputs);
  ASSERT_EQ(outputs.size(), 1u);
  output_qparams.clear();
  for (const auto& output : outputs) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    output_qparams.push_back(GetDataQuantParams<QType>(
        gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
  }
}

template <typename QType>
void CheckReduceMeanSessionSnapshot(const ReduceMeanSpec& spec) {
  auto options = ReduceMeanProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  std::vector<QuantParams<QType>> output_params;
  ASSERT_NO_FATAL_FAILURE(ComputeReduceMeanOutputQuantParams<QType>(spec, output_params));
  auto build = [&](ModelTestBuilder& builder) { BuildReduceMeanQDQModel<QType>(builder, spec, output_params); };
  auto check = [&](const nlohmann::json& graph) { AssertReduceMeanSessionGraph<QType>(graph, spec, output_params); };
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/reducemean", check);
}

}  // namespace

class QnnSnapshot_ReduceMean_SessionTest : public QnnHTPBackendTests,
                                           public ::testing::WithParamInterface<ReduceMeanSpec> {};
TEST_P(QnnSnapshot_ReduceMean_SessionTest, Case) {
  if (GetParam().signed_qdq)
    CheckReduceMeanSessionSnapshot<int8_t>(GetParam());
  else
    CheckReduceMeanSessionSnapshot<uint8_t>(GetParam());
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMean_SessionTest, ::testing::ValuesIn(kReduceMeanSpecs),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime
#endif
