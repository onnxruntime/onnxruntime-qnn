// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "gtest/gtest.h"
#include "QnnOpDef.h"

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"
#include "test/providers/qnn/test_support/builder/opbuilder/fusedmatmul/fusedmatmul_specs.h"

namespace onnxruntime::test {

inline void BuildFusedMatMulBuilderModel(qnn::QnnModelWrapper& wrapper, OpBuilderTestContext& ctx,
                                         const FusedMatMulSpec& spec) {
  const auto* builder = qnn::GetOpBuilder("FusedMatMul");
  ASSERT_NE(builder, nullptr);

  const auto dtype = spec.data == FusedMatMulData::Fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                                        : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  FakeValueInfo input_a{kFusedMatMulInputA, dtype, spec.a_shape, nullptr, nullptr, {}};
  FakeValueInfo input_b{kFusedMatMulInputB, dtype, spec.b_shape, nullptr, nullptr, {}};
  FakeValueInfo output{kFusedMatMulOutput, dtype, spec.output_shape, nullptr, nullptr, {}};
  const float alpha = spec.alpha;
  // The generic fake graph's attribute decoder handles integer, string, and
  // integer-array payloads. Provide alpha's float payload only in this mock.
  FakeOpAttr alpha_attr{"alpha", OrtOpAttrType::ORT_OP_ATTR_FLOAT, {}, 0, {}};
  static_assert(sizeof(alpha_attr.int64_value) >= sizeof(alpha));
  std::memcpy(&alpha_attr.int64_value, &alpha, sizeof(alpha));
  auto trans_a = FakeOpAttr::MakeInt64("transA", spec.trans_a);
  auto trans_b = FakeOpAttr::MakeInt64("transB", spec.trans_b);
  auto batch_a = FakeOpAttr::MakeInt64("transBatchA", !spec.batch_perm_a.empty());
  auto batch_b = FakeOpAttr::MakeInt64("transBatchB", !spec.batch_perm_b.empty());
  FakeNode node{kFusedMatMulNode,
                "FusedMatMul",
                "com.microsoft",
                1,
                {&input_a, &input_b},
                {&output},
                {{trans_a.name, &trans_a},
                 {trans_b.name, &trans_b},
                 {batch_a.name, &batch_a},
                 {batch_b.name, &batch_b},
                 {alpha_attr.name, &alpha_attr}}};

  OrtApi api{};
  InstallFakeGraphApiStubs(api);
  api.ReadOpAttr = [](const OrtOpAttr* attr, OrtOpAttrType type, void* buffer,
                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
    const auto& fake = *reinterpret_cast<const FakeOpAttr*>(attr);
    if (type != fake.type || (type != OrtOpAttrType::ORT_OP_ATTR_FLOAT && type != OrtOpAttrType::ORT_OP_ATTR_INT)) {
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Unexpected FusedMatMul attribute type");
    }
    *out_size = type == OrtOpAttrType::ORT_OP_ATTR_FLOAT ? sizeof(float) : sizeof(int64_t);
    if (buffer != nullptr) {
      if (buffer_size < *out_size) {
        return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "FusedMatMul attribute buffer is too small");
      }
      std::memcpy(buffer, &fake.int64_value, *out_size);
    }
    return nullptr;
  };

  OrtGlobalApiOverride scoped_api(&api);
  OrtNodeUnit unit(node.AsNode(), api);
  const auto status = builder->AddToModelBuilder(wrapper, unit, ctx.ort_logger, false);
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

inline void AssertFusedMatMulAlphaConstant(qnn::QnnModelWrapper& wrapper, const FusedMatMulSpec& spec) {
  if (spec.alpha == 1.0f) {
    return;
  }
  for (const auto& node : wrapper.GetQnnJSONGraph().at("graph").at("nodes")) {
    if (node.at("type") != QNN_OP_ELEMENT_WISE_MULTIPLY) {
      continue;
    }
    const auto name = node.at("input_names").at(1).get<std::string>();
    ASSERT_TRUE(wrapper.IsQnnTensorWrapperExist(name));
    // Ordinary static bytes are not included in JSON. Check the actual buffer
    // attached to the multiplier that the graph oracle just verified.
    const auto& tensor = wrapper.GetQnnTensorWrapper(name).GetQnnTensor();
    const auto& buffer = qnn::GetQnnTensorClientBuf(tensor);
    ASSERT_NE(buffer.data, nullptr);
    if (spec.data == FusedMatMulData::Fp16) {
      uint16_t bits{};
      ASSERT_EQ(buffer.dataSize, sizeof(bits));
      std::memcpy(&bits, buffer.data, sizeof(bits));
      EXPECT_EQ(bits, Ort::Float16_t(spec.alpha).val);
    } else {
      float value{};
      ASSERT_EQ(buffer.dataSize, sizeof(value));
      std::memcpy(&value, buffer.data, sizeof(value));
      EXPECT_FLOAT_EQ(value, spec.alpha);
    }
    return;
  }
  FAIL() << "No emitted alpha multiplier";
}

}  // namespace onnxruntime::test
