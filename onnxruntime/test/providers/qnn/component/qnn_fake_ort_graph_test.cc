// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <cstring>

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"

namespace onnxruntime::test {

TEST(QnnUnit_FakeOrtGraphTest, FloatAttribute_ReadsSizeAndPayload) {
  OrtApi api{};
  InstallFakeGraphApiStubs(api);
  auto attr = FakeOpAttr::MakeFloat("alpha", 0.2f);
  const auto* handle = reinterpret_cast<const OrtOpAttr*>(&attr);
  size_t size = 0;
  ASSERT_EQ(api.ReadOpAttr(handle, ORT_OP_ATTR_FLOAT, nullptr, 0, &size), nullptr);
  ASSERT_EQ(size, sizeof(float));
  float value = 0.0f;
  ASSERT_EQ(api.ReadOpAttr(handle, ORT_OP_ATTR_FLOAT, &value, sizeof(value), &size), nullptr);
  EXPECT_FLOAT_EQ(value, 0.2f);
}

TEST(QnnUnit_FakeOrtGraphTest, ExistingScalarAttributes_PreservePayloads) {
  OrtApi api{};
  InstallFakeGraphApiStubs(api);
  auto integer = FakeOpAttr::MakeInt64("axis", -7);
  int64_t value = 0;
  size_t size = 0;
  ASSERT_EQ(api.ReadOpAttr(reinterpret_cast<const OrtOpAttr*>(&integer), ORT_OP_ATTR_INT,
                           &value, sizeof(value), &size),
            nullptr);
  EXPECT_EQ(size, sizeof(value));
  EXPECT_EQ(value, -7);
  auto string = FakeOpAttr::MakeString("label", "value");
  char bytes[5]{};
  ASSERT_EQ(api.ReadOpAttr(reinterpret_cast<const OrtOpAttr*>(&string), ORT_OP_ATTR_STRING,
                           bytes, sizeof(bytes), &size),
            nullptr);
  EXPECT_EQ(size, sizeof(bytes));
  EXPECT_EQ(std::memcmp(bytes, "value", sizeof(bytes)), 0);
}

}  // namespace onnxruntime::test

#endif
