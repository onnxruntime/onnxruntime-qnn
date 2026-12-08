// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)
#include "test/providers/qnn/qnn_test_utils.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

template <typename T>
static GetTestModelFn BuildMlaTestCase(int32_t sequence, int32_t total, int32_t offset,
                                       bool has_past = true, bool has_present = true) {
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
    MakeTestInput(builder, "total", TestInputDef<int32_t>({1}, true, std::vector<int32_t>{total}));
    builder.MakeOutput("output");
    std::vector<std::string> outputs{"output"};
    if (has_present) {
      builder.MakeOutput("present_kv");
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

TEST_F(QnnCPUBackendTests, MultiHeadLatentAttention_Fallback) {
  RunQnnModelTest(BuildMlaTestCase<float>(1, 64, 16), ProviderOptions{{"backend_type", "cpu"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::None, ElementwiseAbsoluteVerifier{1e-5f}});
}

#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)) && \
    (QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 38))

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Prefill_FP32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnModelTest(BuildMlaTestCase<float>(4, 4, 16), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_ChunkedPrefill_FP32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnModelTest(BuildMlaTestCase<float>(4, 64, 16), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Decode_FP32) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  for (const int32_t offset : {0, 16}) {
    SCOPED_TRACE(offset);
    RunQnnModelTest(BuildMlaTestCase<float>(1, 64, offset), ProviderOptions{{"backend_type", "htp"}}, 13,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
  }
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Prefill_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnModelTest(BuildMlaTestCase<Ort::Float16_t>(4, 4, 16), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_Decode_FP16) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnModelTest(BuildMlaTestCase<Ort::Float16_t>(1, 64, 16), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_NoPast) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnModelTest(BuildMlaTestCase<float>(4, 4, 0, false), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}

TEST_F(QnnHTPBackendTests, MultiHeadLatentAttention_NoPresent) {
  SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(QNN_HTP_DEVICE_ARCH_V68);
  RunQnnModelTest(BuildMlaTestCase<float>(1, 64, 0, true, false), ProviderOptions{{"backend_type", "htp"}}, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier{1e-2f}});
}
#endif

}  // namespace test
}  // namespace onnxruntime
#endif
