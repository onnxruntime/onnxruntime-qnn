// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

#ifdef QNN_GROUP_QUERY_ATTENTION_AVAILABLE

namespace onnxruntime::test {

TEST(QnnUnit_GroupQueryAttentionOpBuilderTest, NativeLayoutOnlyForOptedInHtpFp16Cache) {
  const auto* builder = qnn::GetOpBuilder("GroupQueryAttention");
  ASSERT_NE(builder, nullptr);

  for (const auto backend : {qnn::QnnBackendType::HTP, qnn::QnnBackendType::GPU}) {
    for (const auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT}) {
      for (const bool enabled : {false, true}) {
        SCOPED_TRACE(::testing::Message() << static_cast<int>(backend) << " " << type << " " << enabled);
        OpBuilderTestContext ctx;
        ctx.input_info.indices = {{"query", 0}, {"key", 1}, {"value", 2}, {"past_key", 3}, {"past_value", 4}, {"seqlens_k", 5}, {"total_sequence_length", 6}};
        ctx.output_info.indices = {{"output", 0}, {"present_key", 1}, {"present_value", 2}};
        qnn::ModelSettings settings{};
        settings.enable_htp_native_kvcache = enabled;
        auto wrapper = ctx.CreateWrapper(settings, backend);
        const std::vector<int64_t> cache_shape{1, 1, 128, 64};
        auto node = MakeMockNodeUnit(
            "GroupQueryAttention",
            {MakeMockIODef("query", type, std::vector<int64_t>{1, 1, 128}),
             MakeMockIODef("key", type, std::vector<int64_t>{1, 1, 64}),
             MakeMockIODef("value", type, std::vector<int64_t>{1, 1, 64}),
             MakeMockIODef("past_key", type, cache_shape),
             MakeMockIODef("past_value", type, cache_shape),
             MakeMockIODef("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, std::vector<int64_t>{1}),
             MakeMockIODef("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, std::vector<int64_t>{1})},
            {MakeMockIODef("output", type, std::vector<int64_t>{1, 1, 128}),
             MakeMockIODef("present_key", type, cache_shape),
             MakeMockIODef("present_value", type, cache_shape)},
            "gqa", "com.microsoft", 1, 0,
            {FakeOpAttr::MakeInt64("num_heads", 2), FakeOpAttr::MakeInt64("kv_num_heads", 1)});
        const auto status = builder->AddToModelBuilder(*wrapper, node, ctx.ort_logger, false);
        ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

        const bool native = enabled && backend == qnn::QnnBackendType::HTP &&
                            type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        for (const char* name : {"past_key", "past_value", "present_key", "present_value"}) {
          EXPECT_EQ(qnn::GetQnnTensorDataFormat(wrapper->GetQnnTensorWrapper(name).GetQnnTensor()),
                    native ? QNN_TENSOR_DATA_FORMAT_HMX_WEIGHT_LAYOUT : QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER)
              << name;
        }
        for (const char* name : {"query", "key", "value", "output"}) {
          EXPECT_EQ(qnn::GetQnnTensorDataFormat(wrapper->GetQnnTensorWrapper(name).GetQnnTensor()),
                    QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER)
              << name;
        }
      }
    }
  }
}

}  // namespace onnxruntime::test

#endif  // QNN_GROUP_QUERY_ATTENTION_AVAILABLE
#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
