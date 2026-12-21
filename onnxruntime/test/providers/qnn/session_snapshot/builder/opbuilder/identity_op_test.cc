// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/identity/identity_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_Identity_SessionTest : public ::testing::TestWithParam<IdentitySpec> {};

TEST_P(QnnSnapshot_Identity_SessionTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  auto build = [spec](ModelTestBuilder& builder) {
    std::vector<QuantParams<uint8_t>> unused;
    BuildQDQIdentityModel(spec)(builder, unused);
  };
  auto check = [spec](const nlohmann::json& graph) { AssertIdentityQdqSessionGraph(graph, spec); };
  AssertSessionSnapshotJson(build, options, spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/identity", check);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Identity_SessionTest, ::testing::Values(kIdentitySpecs[0]),
    [](const ::testing::TestParamInfo<IdentitySpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif
