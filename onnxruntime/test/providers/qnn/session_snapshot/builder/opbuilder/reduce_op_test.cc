// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemean_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reducemin_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {

namespace {

std::vector<ReduceMinSpec> GetReduceMinSessionSpecs() {
  std::vector<ReduceMinSpec> result;
  for (const auto& spec : kReduceMinHtpSpecs) {
    if (std::string(spec.name) == "ReduceMinU8Opset18") result.push_back(spec);
  }
  return result;
}

template <typename QType>
void RunReduceMinQDQSessionSnapshot(const ReduceMinSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";  // Match the Accuracy helper default.
#endif
  const auto input = MakeReduceMinInput<TestInputDef<float>>(spec);
  const auto input_params = GetTestInputQuantParams<QType>(input);
  QuantParams<QType> output_params;
  auto build_float = BuildReduceMinFp32Model(spec, input);
  auto build_qdq = BuildReduceMinQDQModel(spec, input, input_params);
  GetTestModelFn build_session = [&](ModelTestBuilder& builder) {
    ModelTestBuilder float_builder;
    build_float(float_builder);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", spec.opset}, {kMSDomain, 1}}) {
      auto* opset = float_builder.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    float_builder.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string model_data;
    ASSERT_TRUE(float_builder.model_.SerializeToString(&model_data));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(model_data, "reducemin_snapshot_f32", float_builder.feeds_, outputs);
    ASSERT_EQ(outputs.size(), 1u);
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    EXPECT_EQ(info.GetShape(), spec.output_shape);
    const gsl::span<const float> values(outputs[0].GetTensorData<float>(), info.GetElementCount());
    output_params = GetDataQuantParams<QType>(values);
    std::vector<QuantParams<QType>> params{output_params};
    build_qdq(builder, params);
    const auto& reference = float_builder.feeds_.at("input");
    const auto& actual = builder.feeds_.at("input");
    ASSERT_EQ(actual.GetTensorTypeAndShapeInfo().GetElementCount(), reference.GetTensorTypeAndShapeInfo().GetElementCount());
    const auto count = reference.GetTensorTypeAndShapeInfo().GetElementCount();
    for (size_t i = 0; i < count; ++i) EXPECT_EQ(actual.GetTensorData<float>()[i], reference.GetTensorData<float>()[i]);
  };
  auto check_graph = [&](const nlohmann::json& graph) {
    ::testing::Test::RecordProperty("qnn_graph", graph.dump());
    AssertReduceMinGraph(graph, spec, spec.profile == ReduceMinProfile::QdqU8 ? 0x0408 : 0x0308,
                         input_params.scale, input_params.zero_point, output_params.scale, output_params.zero_point);
  };
  // Preserve the existing session golden key while restoring the legacy runtime case ID.
  AssertSessionSnapshotJson(build_session, options, spec.opset, "Opset18_QdqU8",
                            "session_snapshot/builder/opbuilder/reducemin", check_graph);
}

}  // namespace

class QnnSnapshot_ReduceMin_SessionTest : public ::testing::TestWithParam<ReduceMinSpec> {};

TEST_P(QnnSnapshot_ReduceMin_SessionTest, Case) {
  const auto& spec = GetParam();
  if (spec.profile == ReduceMinProfile::QdqU8) {
    RunReduceMinQDQSessionSnapshot<uint8_t>(spec);
  } else {
    RunReduceMinQDQSessionSnapshot<int8_t>(spec);
  }
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMin_SessionTest, ::testing::ValuesIn(GetReduceMinSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceMinSpec>& info) { return std::string(info.param.name); });

#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

namespace {

std::vector<ReduceMeanSpec> GetReduceMeanSessionSpecs() {
  std::vector<ReduceMeanSpec> result;
  for (const auto& spec : kReduceMeanSpecs) {
    if (std::string(spec.name) == "ReduceMeanU8Opset18") result.push_back(spec);
  }
  return result;
}

// Snapshot metadata must use the actual CPU float outputs, just as
// TestQDQModelAccuracy does. An analytic mean or fixed scale would change parity.
template <typename QType>
void MakeReduceMeanOutputQuantParams(const ReduceMeanSpec& spec,
                                     std::vector<QuantParams<QType>>& output_qparams) {
  ModelTestBuilder helper;
  BuildReduceMeanFp32Model(helper, spec);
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
void RunReduceMeanQDQSessionSnapshot(const ReduceMeanSpec& spec) {
  auto options = MakeReduceMeanProviderOptions();
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QType);
  std::vector<QuantParams<QType>> output_params;
  ASSERT_NO_FATAL_FAILURE(MakeReduceMeanOutputQuantParams<QType>(spec, output_params));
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
    RunReduceMeanQDQSessionSnapshot<int8_t>(GetParam());
  else
    RunReduceMeanQDQSessionSnapshot<uint8_t>(GetParam());
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMean_SessionTest, ::testing::ValuesIn(GetReduceMeanSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceMeanSpec>& info) { return std::string(info.param.name); });

#endif

}  // namespace test
}  // namespace onnxruntime

#endif
