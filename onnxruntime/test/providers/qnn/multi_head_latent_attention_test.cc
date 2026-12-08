// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)
#include <algorithm>
#include <filesystem>

#include <gsl/util>

#include "QnnOpDef.h"
#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_test_utils.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

template <typename T>
static GetTestModelFn BuildMlaTestCase(int32_t sequence, int32_t total, int32_t offset,
                                       bool has_past = true, bool has_present = true,
                                       bool total_is_initializer = false) {
  return [=](ModelTestBuilder& builder) {
    constexpr int32_t heads = 2;
    constexpr int32_t width = 32;
    constexpr int32_t value_size = 16;
    constexpr int32_t capacity = 128;
    MakeTestInput(builder, "query", TestInputDef<T>({1, sequence, heads * width}, false, T{-1.0f}, T{1.0f}));
    MakeTestInput(builder, "key", TestInputDef<T>({1, sequence, width}, false, T{-1.0f}, T{1.0f}));
    if (has_past) {
      MakeTestInput(builder, "past_kv", TestInputDef<T>({1, 1, capacity, width}, false, T{-1.0f}, T{1.0f}));
    }
    MakeTestInput(builder, "seqlens_k", TestInputDef<int32_t>({1}, false, std::vector<int32_t>{total - 1}));
    MakeTestInput(builder, "total", TestInputDef<int32_t>({1}, total_is_initializer, std::vector<int32_t>{total}));
    builder.MakeOutput<T>("output", std::vector<int64_t>{1, sequence, heads * value_size});
    std::vector<std::string> outputs{"output"};
    if (has_present) {
      // Match fixed-capacity models even when total is a runtime input.
      builder.MakeOutput<T>("present_kv", std::vector<int64_t>{1, 1, has_past ? std::max(capacity, total) : total, width});
      outputs.push_back("present_kv");
    }
    const std::vector<std::string> inputs{"query", "key", has_past ? "past_kv" : "", "seqlens_k", "total"};
    std::vector<ONNX_NAMESPACE::AttributeProto> attrs{
        builder.MakeScalarAttribute("num_heads", int64_t{heads}),
        builder.MakeScalarAttribute("v_head_size", int64_t{value_size}),
        builder.MakeScalarAttribute("scale", 0.37f)};
    if (offset != 0) {
      attrs.push_back(builder.MakeScalarAttribute("v_offset", static_cast<int64_t>(offset)));
    }
    builder.AddNode("mla", "MultiHeadLatentAttention", inputs, outputs, kMSDomain, attrs);
  };
}

static void RunMlaModelTest(const GetTestModelFn& build_test_case, const ProviderOptions& provider_options,
                            int opset, const EPVerificationParams& verification) {
  ModelTestBuilder helper;
  build_test_case(helper);
  for (const auto& [domain, version] : std::unordered_map<std::string, int>{{"", opset}, {kMSDomain, 1}}) {
    auto* import = helper.model_.add_opset_import();
    import->set_domain(domain);
    import->set_version(version);
  }
  helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  std::string model_data;
  ASSERT_TRUE(helper.model_.SerializeToString(&model_data));
  std::vector<Ort::Value> expected, actual;
  ASSERT_NO_FATAL_FAILURE(InferenceModelCPU(model_data, "MLA_CPU", helper.feeds_, expected));
  ASSERT_NO_FATAL_FAILURE(InferenceModel(model_data, "MLA_QNN", provider_options, verification.ep_node_assignment,
                                         helper.feeds_, actual));
  ASSERT_EQ(expected.size(), actual.size());
  ASSERT_EQ(expected.size(), static_cast<size_t>(helper.model_.graph().output_size()));
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto& name = helper.model_.graph().output(static_cast<int>(i)).name();
    if (name != "present_kv") {
      VerifyOutput(name, expected[i], actual[i], verification.tensor_verifier);
      continue;
    }
    const auto info = expected[i].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    ASSERT_EQ(shape, actual[i].GetTensorTypeAndShapeInfo().GetShape());
    ASSERT_EQ(info.GetElementType(), actual[i].GetTensorTypeAndShapeInfo().GetElementType());
    ASSERT_EQ(expected[i].GetTensorSizeInBytes(), actual[i].GetTensorSizeInBytes());
    ASSERT_EQ(shape.size(), 4u);
    ASSERT_EQ(shape[0], 1);
    ASSERT_EQ(shape[1], 1);
    ASSERT_GT(shape[3], 0);
    const int64_t valid_rows = static_cast<int64_t>(helper.feeds_.at("seqlens_k").GetTensorData<int32_t>()[0]) + 1;
    ASSERT_GT(valid_rows, 0);
    ASSERT_LE(valid_rows, shape[2]);
    const size_t valid_bytes = expected[i].GetTensorSizeInBytes() / static_cast<size_t>(shape[2]) *
                               static_cast<size_t>(valid_rows);
    const int64_t valid_shape[] = {valid_rows, shape[3]};
    const auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    // Like GQA UTs, compare views of filled rows; CPU MLA leaves the unused tail uninitialized.
    auto expected_view = Ort::Value::CreateTensor(memory_info, const_cast<void*>(expected[i].GetTensorRawData()),
                                                  valid_bytes, valid_shape, 2, info.GetElementType());
    auto actual_view = Ort::Value::CreateTensor(memory_info, const_cast<void*>(actual[i].GetTensorRawData()),
                                                valid_bytes, valid_shape, 2, info.GetElementType());
    VerifyOutput(name, expected_view, actual_view, verification.tensor_verifier);
  }
}

TEST_F(QnnCPUBackendTests, MultiHeadLatentAttention_Fallback) {
  RunMlaModelTest(BuildMlaTestCase<float>(1, 64, 16), ProviderOptions{{"backend_type", "cpu"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier{1e-5f}});
}

#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)) && \
    defined(QNN_OP_MULTI_HEAD_LATENT_ATTENTION)

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Prefill_FP32_Fallback) {
  RunMlaModelTest(BuildMlaTestCase<float>(4, 4, 16), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_ChunkedPrefill_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMlaModelTest(BuildMlaTestCase<Ort::Float16_t>(4, 64, 16), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Decode_FP32_Fallback) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  for (const int32_t offset : {0, 16}) {
    SCOPED_TRACE(offset);
    RunMlaModelTest(BuildMlaTestCase<float>(1, 64, offset), ProviderOptions{{"backend_type", "htp"}}, 13,
                    EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier{1e-2f}});
  }
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Prefill_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  const auto graph_dir = std::filesystem::temp_directory_path() / "MultiHeadLatentAttention_Prefill_FP16";
  std::filesystem::remove_all(graph_dir);
  ASSERT_TRUE(std::filesystem::create_directories(graph_dir));
  auto cleanup = gsl::finally([&graph_dir]() { std::filesystem::remove_all(graph_dir); });
  ProviderOptions options{{"backend_type", "htp"}, {"dump_json_qnn_graph", "1"}, {"json_qnn_graph_dir", graph_dir.string()}};
  ASSERT_NO_FATAL_FAILURE(RunMlaModelTest(BuildMlaTestCase<Ort::Float16_t>(4, 4, 16), options, 13,
                                          EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}}));
  AssertOpInQnnGraph(graph_dir, QNN_OP_MULTI_HEAD_LATENT_ATTENTION, 1);
  AssertOpInQnnGraph(graph_dir, QNN_OP_GROUP_QUERY_ATTENTION, 0);
  AssertOpInQnnGraph(graph_dir, "StridedSlice", 0);
  AssertOpInQnnGraph(graph_dir, "Reshape", 0);
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Decode_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMlaModelTest(BuildMlaTestCase<Ort::Float16_t>(1, 64, 16, /*has_past=*/true, /*has_present=*/true,
                                                   /*total_is_initializer=*/false),
                  ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_NoPast_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMlaModelTest(BuildMlaTestCase<Ort::Float16_t>(4, 4, 0, false), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_NoPresent_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunMlaModelTest(BuildMlaTestCase<Ort::Float16_t>(1, 64, 0, true, false), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_ConstantTotal_FP16_Fallback) {
  RunMlaModelTest(BuildMlaTestCase<Ort::Float16_t>(4, 4, 16, /*has_past=*/true, /*has_present=*/true,
                                                   /*total_is_initializer=*/true),
                  ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier{1e-2f}});
}
#endif

}  // namespace test
}  // namespace onnxruntime
#endif
