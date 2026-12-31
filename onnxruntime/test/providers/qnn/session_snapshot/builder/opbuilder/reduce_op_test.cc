// Copyright (c) Microsoft Corporation. All rights reserved.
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
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_l2_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_max_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_mean_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_min_util.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reduce/reduce_sum_util.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_ReduceL2_Session_SharedAxesTest : public QnnHTPBackendTests {};

TEST_F(QnnSnapshot_ReduceL2_Session_SharedAxesTest, SharedAxesInitializer_TwoReductions) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  const auto& s = kReduceL2SharedAxesSpec.reduction;
  AssertSessionSnapshotJson(BuildReduceL2SharedAxesModel(), options, s.opset, s.name, "", [](const nlohmann::json& graph) { AssertReduceL2SharedAxesGraph(graph); }, __FILE__);
}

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
  QuantParams<QType> output_params{};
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

class QnnSnapshot_ReduceMin_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceMinSpec> {};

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

namespace {

std::vector<ReduceMaxSpec> GetReduceMaxSessionSpecs() {
  std::vector<ReduceMaxSpec> result;
  for (const auto& spec : kReduceMaxHtpSpecs) {
    if (spec.session_snapshot) result.push_back(spec);
  }
  return result;
}

std::vector<ReduceSumSpec> GetReduceSumSessionSpecs() {
  std::vector<ReduceSumSpec> result;
  for (const auto& spec : kReduceSumHtpSpecs) {
    if (spec.session_snapshot) result.push_back(spec);
  }
  return result;
}

template <typename GraphCheck>
void RunReduceQDQSessionSnapshot(const GetTestModelFn& build_float, const GetTestQDQModelFn<uint8_t>& build_qdq,
                                 const ProviderOptions& options, int opset_version, const char* case_id,
                                 size_t output_count, GraphCheck check_graph) {
  // Preserve the legacy/Accuracy default before CPU reference or session preparation.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  std::vector<QuantParams<uint8_t>> output_params;
  auto build = [&](ModelTestBuilder& model) {
    // Same maintained CPU reference and output calibration as TestQDQModelAccuracy.
    ModelTestBuilder reference;
    build_float(reference);
    for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset_version}, {kMSDomain, 1}}) {
      auto* opset = reference.model_.add_opset_import();
      opset->set_domain(domain);
      opset->set_version(version);
    }
    reference.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    std::string serialized;
    ASSERT_TRUE(reference.model_.SerializeToString(&serialized));
    std::vector<Ort::Value> outputs;
    InferenceModelCPU(serialized, "reduce_session_float_reference", reference.feeds_, outputs);
    ASSERT_EQ(outputs.size(), output_count);
    for (const auto& output : outputs) {
      const auto info = output.GetTensorTypeAndShapeInfo();
      ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      output_params.push_back(GetDataQuantParams<uint8_t>(
          gsl::span<const float>(output.GetTensorData<float>(), info.GetElementCount())));
    }
    build_qdq(model, output_params);
  };
  AssertSessionSnapshotJson(build, options, opset_version, case_id, "session_snapshot/builder/opbuilder/reduce",
                            [&](const nlohmann::json& graph) {
                              check_graph(graph, output_params);
                            });
}

}  // namespace

class QnnSnapshot_ReduceMax_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceMaxSpec> {};
TEST_P(QnnSnapshot_ReduceMax_SessionTest, Case) {
  const auto& spec = GetParam();
  RunReduceQDQSessionSnapshot(BuildReduceMaxFp32Model(spec), BuildReduceMaxQDQModel<uint8_t>(spec),
                              MakeReduceMaxProviderOptions(), spec.opset, spec.case_id, 1u,
                              [&](const auto& graph, const auto& output_params) {
                                const auto input_params = GetTestInputQuantParams<uint8_t>(MakeReduceMaxInput(spec));
                                AssertReduceMaxQDQGraph(graph, spec, input_params, output_params);
                              });
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceMax_SessionTest, ::testing::ValuesIn(GetReduceMaxSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceMaxSpec>& info) { return std::string(info.param.case_id); });

class QnnSnapshot_ReduceSum_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<ReduceSumSpec> {};
TEST_P(QnnSnapshot_ReduceSum_SessionTest, Case) {
  const auto& spec = GetParam();
  RunReduceQDQSessionSnapshot(BuildReduceSumFp32Model(spec), BuildReduceSumQDQModel<uint8_t>(spec),
                              MakeReduceSumProviderOptions(spec), spec.opset, spec.case_id, spec.shared_axes ? 2u : 1u,
                              [&](const auto& graph, const auto& output_params) {
                                const auto input_params = GetTestInputQuantParams<uint8_t>(MakeReduceSumInput(spec));
                                AssertReduceSumQDQGraph(graph, spec, input_params, output_params);
                              });
}
INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_ReduceSum_SessionTest, ::testing::ValuesIn(GetReduceSumSessionSpecs()),
    [](const ::testing::TestParamInfo<ReduceSumSpec>& info) { return std::string(info.param.case_id); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
