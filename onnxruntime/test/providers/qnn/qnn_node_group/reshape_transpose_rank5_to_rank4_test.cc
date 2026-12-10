// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <limits>
#include <vector>

#include <gsl/util>
#include "gtest/gtest.h"

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

namespace {

// Builds: Input -> Add -> Reshape(rank-5) -> Transpose -> Reshape -> Add -> Output
// The Add ops surround the fusion pattern so the Reshape/Transpose/Reshape triple is
// fully internal to the QNN subgraph and the fusion can fire.
GetTestModelFn BuildRank5ToRank4FloatTestCase(const std::vector<int64_t>& input_shape,
                                              const std::vector<int64_t>& reshape1_shape,
                                              const std::vector<int64_t>& perm,
                                              const std::vector<int64_t>& reshape2_shape) {
  return [input_shape, reshape1_shape, perm, reshape2_shape](ModelTestBuilder& builder) -> void {
    builder.graph_->set_name("rank5_to_rank4_fusion_float_graph");

    auto input_def = TestInputDef<float>(input_shape, false, -1.0f, 1.0f);
    MakeTestInput<float>(builder, "input", input_def);

    builder.MakeScalarInitializer<float>("add_const1", 1.0f);
    builder.AddNode("add1", "Add", {"input", "add_const1"}, {"add1_out"}, kOnnxDomain);

    builder.Make1DInitializer<int64_t>("reshape1_shape", reshape1_shape);
    builder.AddNode("reshape1", "Reshape", {"add1_out", "reshape1_shape"}, {"reshape1_out"}, kOnnxDomain);

    builder.AddNode("transpose", "Transpose", {"reshape1_out"}, {"transpose_out"}, kOnnxDomain,
                    {test::MakeAttribute("perm", perm)});

    builder.Make1DInitializer<int64_t>("reshape2_shape", reshape2_shape);
    builder.AddNode("reshape2", "Reshape", {"transpose_out", "reshape2_shape"}, {"reshape2_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("add_const2", 1.0f);
    builder.AddNode("add2", "Add", {"reshape2_out", "add_const2"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

// Builds QDQ Reshape(rank-5) -> Transpose -> Reshape with a standalone U8 -> U16 requantization after the Transpose.
GetTestModelFn BuildRank5ToRank4RequantTestCase() {
  return [](ModelTestBuilder& builder) -> void {
    builder.graph_->set_name("rank5_to_rank4_fusion_requant_graph");

    constexpr float kScaleU8 = 1.0f / 128.0f;
    constexpr uint8_t kZeroPointU8 = 128;
    constexpr float kScaleU16 = 1.0f / 32768.0f;
    constexpr uint16_t kZeroPointU16 = 32768;

    MakeTestInput<float>(builder, "input", TestInputDef<float>({1, 6, 5, 16}, false, -1.0f, 1.0f));

    builder.MakeScalarInitializer<float>("add_const1", 0.0f);
    builder.AddNode("add1", "Add", {"input", "add_const1"}, {"add1_out"}, kOnnxDomain);
    const std::string reshape1_in = AddQDQNodePair<uint8_t>(builder, "qdq_reshape1_in", "add1_out",
                                                            kScaleU8, kZeroPointU8);

    builder.Make1DInitializer<int64_t>("reshape1_shape", {1, 6, 5, 4, 4});
    builder.AddNode("reshape1", "Reshape", {reshape1_in, "reshape1_shape"}, {"reshape1_out"}, kOnnxDomain);
    const std::string transpose_in = AddQDQNodePair<uint8_t>(builder, "qdq_reshape1_out", "reshape1_out",
                                                             kScaleU8, kZeroPointU8);

    builder.AddNode("transpose", "Transpose", {transpose_in}, {"transpose_out"}, kOnnxDomain,
                    {test::MakeAttribute("perm", std::vector<int64_t>{0, 3, 1, 2, 4})});
    const std::string requant_in = AddQDQNodePair<uint8_t>(builder, "qdq_transpose_out", "transpose_out",
                                                           kScaleU8, kZeroPointU8);
    const std::string reshape2_in = AddQDQNodePair<uint16_t>(builder, "qdq_requant", requant_in,
                                                             kScaleU16, kZeroPointU16, /*use_ms_domain=*/true);

    builder.Make1DInitializer<int64_t>("reshape2_shape", {4, 6, 5, 2, 2});
    builder.AddNode("reshape2", "Reshape", {reshape2_in, "reshape2_shape"}, {"reshape2_out"}, kOnnxDomain);
    const std::string post_add_in = AddQDQNodePair<uint16_t>(builder, "qdq_reshape2_out", "reshape2_out",
                                                             kScaleU16, kZeroPointU16, /*use_ms_domain=*/true);

    builder.MakeScalarInitializer<float>("add_const2", 0.0f);
    builder.AddNode("add2", "Add", {post_add_in, "add_const2"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

// Builds QDQ Add -> Reshape(rank-5) -> Transpose -> Reshape -> Add with one encoding on every activation.
template <typename QuantType = uint8_t>
GetTestModelFn BuildRank5ToRank4QdqTestCase(const std::vector<int64_t>& input_shape,
                                            const std::vector<int64_t>& reshape1_shape,
                                            const std::vector<int64_t>& perm,
                                            const std::vector<int64_t>& reshape2_shape) {
  return [input_shape, reshape1_shape, perm, reshape2_shape](ModelTestBuilder& builder) -> void {
    builder.graph_->set_name("rank5_to_rank4_fusion_qdq_graph");

    constexpr QuantType kZeroPoint = static_cast<QuantType>(std::numeric_limits<QuantType>::max() / 2 + 1);
    constexpr float kScale = 1.0f / static_cast<float>(kZeroPoint);

    MakeTestInput<float>(builder, "input", TestInputDef<float>(input_shape, false, -1.0f, 1.0f));

    builder.MakeScalarInitializer<float>("add_const1", 0.0f);
    builder.AddNode("add1", "Add", {"input", "add_const1"}, {"add1_out"}, kOnnxDomain);
    const std::string reshape1_in = AddQDQNodePair<QuantType>(builder, "qdq_reshape1_in", "add1_out",
                                                              kScale, kZeroPoint);

    builder.Make1DInitializer<int64_t>("reshape1_shape", reshape1_shape);
    builder.AddNode("reshape1", "Reshape", {reshape1_in, "reshape1_shape"}, {"reshape1_out"}, kOnnxDomain);
    const std::string transpose_in = AddQDQNodePair<QuantType>(builder, "qdq_reshape1_out", "reshape1_out",
                                                               kScale, kZeroPoint);

    builder.AddNode("transpose", "Transpose", {transpose_in}, {"transpose_out"}, kOnnxDomain,
                    {test::MakeAttribute("perm", perm)});
    const std::string reshape2_in = AddQDQNodePair<QuantType>(builder, "qdq_transpose_out", "transpose_out",
                                                              kScale, kZeroPoint);

    builder.Make1DInitializer<int64_t>("reshape2_shape", reshape2_shape);
    builder.AddNode("reshape2", "Reshape", {reshape2_in, "reshape2_shape"}, {"reshape2_out"}, kOnnxDomain);
    const std::string post_add_in = AddQDQNodePair<QuantType>(builder, "qdq_reshape2_out", "reshape2_out",
                                                              kScale, kZeroPoint);

    builder.MakeScalarInitializer<float>("add_const2", 0.0f);
    builder.AddNode("add2", "Add", {post_add_in, "add_const2"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };
}

ProviderOptions GetProviderOptions() {
  ProviderOptions provider_options;
  provider_options["backend_type"] = "htp";
  return provider_options;
}

}  // namespace

// Positive: scaled-down window-partition pattern.
// [1,133,133,128] -> [19,7,19,7,128] is scaled to
// [1,12,12,8] -> [3,4,3,4,8], with perm=[0,2,1,3,4].
// Reshape creates the selected pair [4,8], so fusion remains enabled
// even when the backend supports the original rank-5 Transpose.
// Merging dims 3,4 (4*8=32) produces rank-4 shapes
// [3,4,3,32] -> [3,3,4,32], with perm=[0,2,1,3].
TEST_F(QnnHTPBackendTests, Rank5ToRank4Fusion_Float_DocstringExample) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4Fusion_Float_DocstringExample";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4FloatTestCase(
                      /*input_shape=*/{1, 12, 12, 8},
                      /*reshape1_shape=*/{3, 4, 3, 4, 8},
                      /*perm=*/{0, 2, 1, 3, 4},
                      /*reshape2_shape=*/{1, 12, 12, 8}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Reshape", 2);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "reshape1_out", {3, 4, 3, 32});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "transpose_out", {3, 3, 4, 32});
}

TEST_F(QnnHTPBackendTests, Rank5ToRank4FusionQdqWindowPartition) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4FusionQdqWindowPartition";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4QdqTestCase(
                      /*input_shape=*/{1, 12, 12, 8},
                      /*reshape1_shape=*/{3, 4, 3, 4, 8},
                      /*perm=*/{0, 2, 1, 3, 4},
                      /*reshape2_shape=*/{1, 12, 12, 8}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Reshape", 2);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_reshape1_out_q_out", {3, 4, 3, 32});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_transpose_out_q_out", {3, 3, 4, 32});
}

TEST_F(QnnHTPBackendTests, Rank5ToRank4Fusion_Float_ChannelSplit_NativeRank5Transpose_NoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4Fusion_Float_ChannelSplit_NativeRank5Transpose_NoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4FloatTestCase(
                      /*input_shape=*/{1, 6, 5, 64},
                      /*reshape1_shape=*/{1, 6, 5, 4, 16},
                      /*perm=*/{0, 3, 1, 2, 4},
                      /*reshape2_shape=*/{4, 6, 5, 16}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "reshape1_out", {1, 6, 5, 4, 16});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "transpose_out", {1, 4, 6, 5, 16});
}

TEST_F(QnnHTPBackendTests, Rank5ToRank4FusionQdqU16ChannelSplit_NativeRank5Transpose_NoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4FusionQdqU16ChannelSplit_NativeRank5Transpose_NoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4QdqTestCase<uint16_t>(
                      /*input_shape=*/{1, 6, 5, 64},
                      /*reshape1_shape=*/{1, 6, 5, 4, 16},
                      /*perm=*/{0, 3, 1, 2, 4},
                      /*reshape2_shape=*/{4, 6, 5, 16}),
                  provider_options,
                  /*opset_version=*/21,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_reshape1_out_q_out", {1, 6, 5, 4, 16});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_transpose_out_q_out", {1, 4, 6, 5, 16});
}

// Regression: Reshape1 splits channels while preserving H/W. Do not flatten those existing
// spatial axes when the backend supports the original rank-5 Transpose.
TEST_F(QnnHTPBackendTests, Rank5ToRank4FusionQdqChannelSplit_NativeRank5Transpose_NoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4FusionQdqChannelSplit_NativeRank5Transpose_NoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4QdqTestCase(
                      /*input_shape=*/{1, 6, 5, 64},
                      /*reshape1_shape=*/{1, 6, 5, 4, 16},
                      /*perm=*/{0, 3, 1, 2, 4},
                      /*reshape2_shape=*/{4, 6, 5, 16}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_reshape1_out_q_out", {1, 6, 5, 4, 16});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_transpose_out_q_out", {1, 4, 6, 5, 16});
}

// The inverse inserts a leading singleton, but still preserves the selected spatial pair.
TEST_F(QnnHTPBackendTests, Rank5ToRank4FusionQdqSpatialMerge_NativeRank5Transpose_NoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4FusionQdqSpatialMerge_NativeRank5Transpose_NoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4QdqTestCase(
                      /*input_shape=*/{4, 6, 5, 16},
                      /*reshape1_shape=*/{1, 4, 6, 5, 16},
                      /*perm=*/{0, 2, 3, 1, 4},
                      /*reshape2_shape=*/{1, 6, 5, 64}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_reshape1_out_q_out", {1, 4, 6, 5, 16});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_transpose_out_q_out", {1, 6, 5, 4, 16});
}

// Same permutation as the channel-split case, but Reshape1 creates the spatial pair from
// a flattened axis. Permutation alone must not disable the rank-4 optimization.
TEST_F(QnnHTPBackendTests, Rank5ToRank4FusionQdqNewSpatialPair) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4FusionQdqNewSpatialPair";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4QdqTestCase(
                      /*input_shape=*/{1, 30, 64},
                      /*reshape1_shape=*/{1, 6, 5, 4, 16},
                      /*perm=*/{0, 3, 1, 2, 4},
                      /*reshape2_shape=*/{4, 6, 5, 16}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Reshape", 2);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_reshape1_out_q_out", {1, 30, 4, 16});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_transpose_out_q_out", {1, 4, 30, 16});
}

// Negative: rank-5 intermediates but no adjacent consecutive pair in perm.
// perm=[0,2,4,1,3] has no p with perm[p+1]==perm[p]+1, so no dims can merge.
// The model still runs on QNN EP via the standalone op builders with 5D tensors intact.
TEST_F(QnnHTPBackendTests, Rank5ToRank4Fusion_Float_NoAdjacentPair_NoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4Fusion_Float_NoAdjacentPair_NoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4FloatTestCase(
                      /*input_shape=*/{6, 4, 5, 6},
                      /*reshape1_shape=*/{2, 3, 4, 5, 6},
                      /*perm=*/{0, 2, 4, 1, 3},
                      /*reshape2_shape=*/{6, 4, 5, 6}),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  // Fusion did not fire: intermediates stay rank-5.
  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Reshape", 2);
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "reshape1_out", {2, 3, 4, 5, 6});
  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "transpose_out", {2, 4, 6, 3, 5});
}

// Negative: rank-4 intermediate tensors. The fusion requires Rank(t1) == Rank(t2) == 5,
// so a Reshape -> Transpose -> Reshape with rank-4 intermediates must not be picked up by
// Rank5ToRank4Fusion. The model still runs on QNN EP via the standalone op builders.
TEST_F(QnnHTPBackendTests, Rank5ToRank4Fusion_Float_Rank4Intermediate_NoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4Fusion_Float_Rank4Intermediate_NoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  // Rank-4 reshape between a rank-2 input and rank-2 output, so the intermediate tensors
  // (t1, t2) are rank-4 -- the fusion's rank-5 condition is unsatisfied.
  auto build_rank4 = [](ModelTestBuilder& builder) -> void {
    builder.graph_->set_name("rank5_to_rank4_fusion_no_fusion_rank4_graph");

    auto input_def = TestInputDef<float>({12, 8}, false, -1.0f, 1.0f);
    MakeTestInput<float>(builder, "input", input_def);

    builder.MakeScalarInitializer<float>("add_const1", 1.0f);
    builder.AddNode("add1", "Add", {"input", "add_const1"}, {"add1_out"}, kOnnxDomain);

    builder.Make1DInitializer<int64_t>("reshape1_shape", {3, 4, 2, 4});
    builder.AddNode("reshape1", "Reshape", {"add1_out", "reshape1_shape"}, {"reshape1_out"}, kOnnxDomain);

    builder.AddNode("transpose", "Transpose", {"reshape1_out"}, {"transpose_out"}, kOnnxDomain,
                    {test::MakeAttribute("perm", std::vector<int64_t>{0, 2, 1, 3})});

    builder.Make1DInitializer<int64_t>("reshape2_shape", {12, 8});
    builder.AddNode("reshape2", "Reshape", {"transpose_out", "reshape2_shape"}, {"reshape2_out"}, kOnnxDomain);

    builder.MakeScalarInitializer<float>("add_const2", 1.0f);
    builder.AddNode("add2", "Add", {"reshape2_out", "add_const2"}, {"output"}, kOnnxDomain);
    builder.MakeOutput("output");
  };

  RunQnnModelTest(build_rank4, provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  // Rank5ToRank4Fusion did not fire; the rank-4 Transpose remains.
  AssertOpInQnnGraph(json_qnn_graph_dir, "Transpose", 1);
  AssertOpInQnnGraph(json_qnn_graph_dir, "Reshape", 2);
}

// Negative: a standalone U8 -> U16 requantization between the Transpose and the second Reshape blocks the fusion.
TEST_F(QnnHTPBackendTests, Rank5ToRank4FusionQdqRequantBoundaryNoFusion) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const std::filesystem::path json_qnn_graph_dir = "Rank5ToRank4FusionQdqRequantBoundaryNoFusion";
  std::filesystem::remove_all(json_qnn_graph_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_qnn_graph_dir));
  auto cleanup = gsl::finally([&json_qnn_graph_dir]() { std::filesystem::remove_all(json_qnn_graph_dir); });

  ProviderOptions provider_options = GetProviderOptions();
  provider_options["dump_json_qnn_graph"] = "1";
  provider_options["json_qnn_graph_dir"] = json_qnn_graph_dir.string();

  RunQnnModelTest(BuildRank5ToRank4RequantTestCase(),
                  provider_options,
                  /*opset_version=*/13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1e-2f)});

  AssertTensorShapeInQnnGraph(json_qnn_graph_dir, "qdq_transpose_out_q_out", {1, 4, 6, 5, 4});
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
