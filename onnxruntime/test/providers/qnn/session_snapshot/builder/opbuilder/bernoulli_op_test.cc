// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/bernoulli/bernoulli_utils.h"

namespace onnxruntime::test {

class QnnSnapshot_Bernoulli_SessionTest : public QnnHTPBackendTests,
                                          public ::testing::WithParamInterface<BernoulliSpec> {};

TEST_P(QnnSnapshot_Bernoulli_SessionTest, Case) {
  const auto& spec = GetParam();
  const auto check_graph = [&spec](const nlohmann::json& graph) { AssertBernoulliHtpGraph(graph, spec); };
  AssertSessionSnapshotJson(BuildBernoulliModel(spec), MakeBernoulliHtpOptions(), spec.opset, spec.name,
                            "session_snapshot/builder/opbuilder/bernoulli", check_graph);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Bernoulli_SessionTest, ::testing::Values(kBernoulliFloat32Spec, kBernoulliInt32OutputSpec),
    [](const ::testing::TestParamInfo<BernoulliSpec>& info) { return std::string(info.param.name); });

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
