// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/non_max_suppression/nonmaxsuppression_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Keep numerical scenario construction local. Literal feeds and initializer
// creation order match the legacy HTP models and the paired session snapshots.
GetTestModelFn BuildNmsAccuracyModel(NmsProfile profile) {
  return [profile](ModelTestBuilder& builder) {
    builder.MakeInput<float>("boxes", {1, 4, 4}, kNmsHtpBoxes);
    builder.MakeInput<float>("scores", {1, 1, 4}, kNmsHtpScores);
    std::string boxes = "boxes";
    std::string scores = "scores";
    if (profile == NmsProfile::Uint8) {
      boxes = AddQDQNodePair<uint8_t>(builder, "qdq_boxes", boxes, kNmsBoxesScale, 0);
      scores = AddQDQNodePair<uint8_t>(builder, "qdq_scores", scores, kNmsScoresScale, 0);
    } else if (profile == NmsProfile::Uint16) {
      boxes = AddQDQNodePair<uint16_t>(builder, "qdq_boxes", boxes, kNmsBoxesScale, 0, true);
      scores = AddQDQNodePair<uint16_t>(builder, "qdq_scores", scores, kNmsScoresScale, 0, true);
    }
    builder.MakeInitializer<int64_t>("max_output_boxes", {}, {2});
    builder.MakeInitializer<float>("iou_threshold", {}, {0.5f});
    builder.MakeInitializer<float>("score_threshold", {}, {0.0f});
    builder.AddNode("nms_node", "NonMaxSuppression",
                    {boxes, scores, "max_output_boxes", "iou_threshold", "score_threshold"},
                    {"selected_indices"}, kOnnxDomain,
                    {MakeAttribute("center_point_box", int64_t{0})});
    builder.MakeOutput<int64_t>("selected_indices", std::vector<int64_t>{2, 3});
  };
}

void RunNmsAccuracy(const NmsRuntimeSpec& spec) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  if (spec.profile == NmsProfile::Float) {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
    SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
#endif
  } else if (spec.profile == NmsProfile::Uint8) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  } else {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint16_t);
  }
  ModelTestBuilder helper;
  BuildNmsAccuracyModel(spec.profile)(helper);
  for (const auto& domain : std::vector<std::pair<std::string, int>>{{"", 11}, {kMSDomain, 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain.first);
    import->set_version(domain.second);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  ASSERT_TRUE(helper.model_.SerializeToString(&model_data));
  std::vector<Ort::Value> expected;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model_data, "NMS_CPU", helper.feeds_, expected));

  const auto slot = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() / ("qnn_nms_accuracy_" + slot);
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
    }
  } cleanup{directory};
  options["dump_json_qnn_graph"] = "1";
  options["json_qnn_graph_dir"] = directory.string();
  bool graph_checked = false;
  std::function<void(const Ort::Session&)> checker = [&](const Ort::Session&) {
    std::vector<std::filesystem::path> dumps;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      if (entry.path().extension() == ".json" && entry.path().filename().string().find("_tensor_log") == std::string::npos) {
        dumps.push_back(entry.path());
      }
    }
    ASSERT_EQ(dumps.size(), 1u);
    std::ifstream stream(dumps[0]);
    ASSERT_TRUE(stream.good());
    const auto graph = nlohmann::json::parse(stream);
    ASSERT_NO_FATAL_FAILURE(AssertNmsGraph(graph, {spec.name, {1, 4, 4}, {1, 1, 4}, 2, 0.5f, 0.0f}, true, spec.profile));
    graph_checked = true;
  };
  std::vector<Ort::Value> actual;
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model_data, "NMS_QNN", options, ExpectedEPNodeAssignment::All,
                                         helper.feeds_, actual, OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                         {}, std::nullopt, &checker));
  ASSERT_TRUE(graph_checked);
  ASSERT_EQ(expected.size(), 1u);
  ASSERT_EQ(actual.size(), 1u);
  const auto exp_info = expected[0].GetTensorTypeAndShapeInfo();
  const auto act_info = actual[0].GetTensorTypeAndShapeInfo();
  EXPECT_EQ(exp_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  EXPECT_EQ(act_info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  const auto exp_shape = exp_info.GetShape();
  const auto act_shape = act_info.GetShape();
  ASSERT_EQ(exp_shape.size(), 2u);
  ASSERT_EQ(act_shape.size(), 2u);
  ASSERT_EQ(exp_shape[1], int64_t{3});
  ASSERT_EQ(act_shape[1], int64_t{3});
  ASSERT_GE(act_shape[0], exp_shape[0]);
  EXPECT_EQ(act_shape, (std::vector<int64_t>{2, 3}));
  // Legacy oracle: compare exactly the first reference-row-count triples,
  // sorting each prefix independently. Padding values are not an oracle.
  using Row = std::array<int64_t, 3>;
  std::vector<Row> exp_rows, act_rows;
  const auto* exp_data = expected[0].GetTensorData<int64_t>();
  const auto* act_data = actual[0].GetTensorData<int64_t>();
  for (int64_t r = 0; r < exp_shape[0]; ++r) {
    exp_rows.push_back({exp_data[3 * r], exp_data[3 * r + 1], exp_data[3 * r + 2]});
    act_rows.push_back({act_data[3 * r], act_data[3 * r + 1], act_data[3 * r + 2]});
  }
  std::sort(exp_rows.begin(), exp_rows.end());
  std::sort(act_rows.begin(), act_rows.end());
  EXPECT_EQ(exp_rows, act_rows);
  EXPECT_EQ(exp_rows, (std::vector<Row>{{0, 0, 0}, {0, 0, 2}}));
}

}  // namespace

class QnnAcc_NonMaxSuppression_AccuracyTest
    : public QnnHTPBackendTests,
      public ::testing::WithParamInterface<NmsRuntimeSpec> {};

TEST_P(QnnAcc_NonMaxSuppression_AccuracyTest, Case) {
  RunNmsAccuracy(GetParam());
}

INSTANTIATE_TEST_SUITE_P(, QnnAcc_NonMaxSuppression_AccuracyTest, ::testing::ValuesIn(kNmsRuntimeSpecs),
                         [](const ::testing::TestParamInfo<NmsRuntimeSpec>& i) { return std::string(i.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_ENABLE_ACCURACY_TESTS
